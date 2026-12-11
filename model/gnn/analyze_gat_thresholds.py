from __future__ import annotations

import csv
import json
from pathlib import Path

import torch

from gat_evaluation import (
    calculate_ranking_metrics,
    load_evaluation_graph,
    load_gat_model,
    predict_mask,
    select_threshold,
    threshold_sweep,
)


ROOT = Path(__file__).resolve().parents[2]
VAL_GRAPH_PATH = ROOT / "data/graphs/fingraph_val.pt"
CHECKPOINT_PATH = ROOT / "saved_models/gat_fraud.pt"
OUTPUT_CSV = ROOT / "results/gat_validation_thresholds.csv"
OUTPUT_JSON = ROOT / "results/gat_selected_threshold.json"


def main():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"GAT checkpoint not found: {CHECKPOINT_PATH}")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    validation_data, val_mask = load_evaluation_graph(
        VAL_GRAPH_PATH,
        checkpoint,
        "val_mask",
        device,
    )
    model = load_gat_model(checkpoint, validation_data, device)
    _, labels, probabilities = predict_mask(model, validation_data, val_mask)

    if len(set(labels.tolist())) < 2:
        raise ValueError("Validation period must contain both fraud and genuine transactions")

    metrics = threshold_sweep(labels, probabilities)
    best = select_threshold(metrics)
    ranking_metrics = calculate_ranking_metrics(labels, probabilities)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    selected = {
        "model": "FinGraph GAT",
        "selection_method": "Maximum validation F1, then precision, then fewer false positives",
        "threshold": best["threshold"],
        "validation_transactions": int(len(labels)),
        "validation_fraud": int((labels == 1).sum()),
        "validation_genuine": int((labels == 0).sum()),
        "validation_roc_auc": ranking_metrics["roc_auc"],
        "validation_pr_auc": ranking_metrics["pr_auc"],
        "metrics_at_selected_threshold": best,
        "checkpoint_best_epoch": int(checkpoint["best_epoch"]),
        "checkpoint_best_validation_pr_auc": float(checkpoint["best_val_pr_auc"]),
        "threshold_sweep_path": str(OUTPUT_CSV),
        "test_set_used": False,
    }
    with OUTPUT_JSON.open("w", encoding="utf-8") as output_file:
        json.dump(selected, output_file, indent=2)

    print("Validation threshold selected:", best["threshold"])
    print("Validation metrics:", best)
    print("Validation PR-AUC:", ranking_metrics["pr_auc"])
    print("Threshold sweep:", OUTPUT_CSV)
    print("Selected threshold:", OUTPUT_JSON)
    print("Test graph was not loaded or evaluated.")


if __name__ == "__main__":
    main()