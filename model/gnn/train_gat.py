from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from gat_model import create_gat_model
from gat_evaluation import filter_target_to_account_edges
from train import (
    calculate_metrics,
    calculate_normalization_stats,
    evaluate,
    get_device,
    load_graph,
    move_graph_to_device,
    normalize_data,
    set_seed,
)


ROOT = Path(__file__).resolve().parents[2]
TRAIN_GRAPH_PATH = ROOT / "data/graphs/fingraph_train.pt"
VAL_GRAPH_PATH = ROOT / "data/graphs/fingraph_val.pt"
MODEL_PATH = ROOT / "saved_models/gat_fraud.pt"
RESULT_PATH = ROOT / "results/gat_phase4_validation.json"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an isolated FinGraph GAT experiment using train and validation graphs."
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.epochs < 1 or args.hidden_channels < 1 or args.heads < 1:
        raise ValueError("epochs, hidden-channels, and heads must be positive")

    set_seed(args.seed)
    device = get_device()
    train_data = load_graph(TRAIN_GRAPH_PATH)
    val_data = load_graph(VAL_GRAPH_PATH)
    val_mask = val_data["transaction"].val_mask.bool()
    filter_target_to_account_edges(val_data, val_mask)

    normalization_stats = calculate_normalization_stats(train_data)
    train_data = move_graph_to_device(
        normalize_data(train_data, normalization_stats),
        device,
    )
    val_data = move_graph_to_device(
        normalize_data(val_data, normalization_stats),
        device,
    )

    model = create_gat_model(
        hidden_channels=args.hidden_channels,
        heads=args.heads,
        dropout=args.dropout,
    ).to(device)

    with torch.no_grad():
        model(train_data.x_dict, train_data.edge_index_dict)

    train_mask = train_data["transaction"].train_mask
    train_y = train_data["transaction"].y[train_mask]
    positive_count = int((train_y == 1).sum())
    negative_count = int((train_y == 0).sum())
    if positive_count == 0:
        raise ValueError("Training graph contains no fraud transactions")

    pos_weight = negative_count / positive_count
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_val_pr_auc = -1.0
    best_epoch = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(train_data.x_dict, train_data.edge_index_dict)
        train_logits = logits[train_mask]
        loss = criterion(train_logits, train_y.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        with torch.no_grad():
            train_probabilities = torch.sigmoid(train_logits).cpu().numpy()
            train_metrics = calculate_metrics(
                train_y.detach().cpu().numpy(),
                train_probabilities,
            )

        val_metrics, _, _ = evaluate(model, val_data, "val_mask")
        history.append({
            "epoch": epoch,
            "train_loss": float(loss.item()),
            "train_pr_auc": train_metrics["pr_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
        })

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"loss={loss.item():.5f} | "
            f"train_pr_auc={train_metrics['pr_auc']:.4f} | "
            f"val_pr_auc={val_metrics['pr_auc']:.4f} | "
            f"val_recall={val_metrics['recall']:.4f}"
        )

        if val_metrics["pr_auc"] is not None and val_metrics["pr_auc"] > best_val_pr_auc:
            best_val_pr_auc = val_metrics["pr_auc"]
            best_epoch = epoch
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_name": "FinGraph GAT",
                "hidden_channels": args.hidden_channels,
                "heads": args.heads,
                "dropout": args.dropout,
                "seed": args.seed,
                "best_epoch": best_epoch,
                "best_val_pr_auc": best_val_pr_auc,
                "normalization_stats": {
                    node_type: {
                        "mean": values["mean"].cpu(),
                        "std": values["std"].cpu(),
                    }
                    for node_type, values in normalization_stats.items()
                },
            }, MODEL_PATH)

    if best_epoch == 0:
        raise RuntimeError("No valid validation PR-AUC was produced")

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    final_val_metrics, _, _ = evaluate(model, val_data, "val_mask")
    results = {
        "model": "FinGraph GAT",
        "phase": "Phase 4 controlled validation experiment",
        "selection_metric": "validation PR-AUC",
        "test_set_used": False,
        "seed": args.seed,
        "hidden_channels": args.hidden_channels,
        "heads": args.heads,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "train_fraud": positive_count,
        "train_genuine": negative_count,
        "positive_class_weight": pos_weight,
        "best_epoch": best_epoch,
        "best_validation_pr_auc": best_val_pr_auc,
        "final_validation_metrics": final_val_metrics,
        "history": history,
        "model_path": str(MODEL_PATH),
    }
    with RESULT_PATH.open("w", encoding="utf-8") as result_file:
        json.dump(results, result_file, indent=2)

    print("Best validation epoch:", best_epoch)
    print("Validation metrics:", final_val_metrics)
    print("Checkpoint:", MODEL_PATH)
    print("Results:", RESULT_PATH)
    print("Test graph was not loaded or evaluated.")


if __name__ == "__main__":
    main()