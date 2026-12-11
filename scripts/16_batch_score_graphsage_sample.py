"""Batch score train and validation rows in the existing GraphSAGE graph sample.

Training-row outputs are explicitly in-sample. Validation and final test outputs
are temporal holdouts and must be used for model-quality reporting instead.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "gnn"))

import evaluate  # noqa: E402
from gnn_model import create_model  # noqa: E402


CHECKPOINT_PATH = ROOT / "saved_models" / "gnn_fraud.pt"
OUTPUT_PATH = ROOT / "reports" / "graphsage_sample_predictions.csv"
HIDDEN_CHANNELS = 32
DROPOUT = 0.30


def predict_split(graph_path: Path, mask_name: str, split_name: str, checkpoint, model, device):
    data = evaluate.load_graph(graph_path)
    tx = data["transaction"]
    if not hasattr(tx, mask_name):
        raise ValueError(f"{graph_path.name} has no {mask_name}")
    target_mask = getattr(tx, mask_name).bool()
    if not target_mask.any():
        raise ValueError(f"{graph_path.name} has an empty {mask_name}")

    data = evaluate.normalize_with_training_stats(data, checkpoint)
    if split_name != "train":
        data = evaluate.remove_target_to_account_edges(data, target_mask)
    data = evaluate.move_graph_to_device(data, device)
    target_mask = target_mask.to(device)

    with torch.no_grad():
        logits = model(data.x_dict, data.edge_index_dict)
        probabilities = torch.sigmoid(logits[target_mask]).cpu().numpy()

    indices = torch.nonzero(target_mask.cpu(), as_tuple=False).view(-1).tolist()
    ids = tx.transaction_id
    steps = tx.step.cpu().numpy()
    labels = tx.y.cpu().numpy()
    records = []
    for pos, graph_index in enumerate(indices):
        records.append((
            str(ids[graph_index]),
            split_name,
            int(steps[graph_index]),
            int(labels[graph_index]),
            float(probabilities[pos]),
        ))
    del data
    return records


def main() -> None:
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    model = create_model(hidden_channels=HIDDEN_CHANNELS, dropout=DROPOUT).to(device)

    # Initialize lazy layers using the smaller training graph before loading weights.
    train_data = evaluate.load_graph(ROOT / "data" / "graphs" / "fingraph_train.pt")
    train_data = evaluate.normalize_with_training_stats(train_data, checkpoint)
    train_data = evaluate.move_graph_to_device(train_data, device)
    with torch.no_grad():
        model(train_data.x_dict, train_data.edge_index_dict)
    del train_data
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_records = []
    splits = [
        (ROOT / "data" / "graphs" / "fingraph_train.pt", "train_mask", "train"),
        (ROOT / "data" / "graphs" / "fingraph_val.pt", "val_mask", "validation"),
    ]
    for graph_path, mask_name, split_name in splits:
        records = predict_split(graph_path, mask_name, split_name, checkpoint, model, device)
        all_records.extend(records)
        fraud_count = sum(row[3] for row in records)
        print(f"{split_name}: scored {len(records):,}; fraud labels {fraud_count:,}", flush=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["transaction_id", "split", "step", "is_fraud", "fraud_probability"])
        writer.writerows(all_records)
    print(f"Saved {len(all_records):,} predictions to {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
