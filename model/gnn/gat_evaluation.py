from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from gat_model import create_gat_model
from gnn_model import add_reverse_relationships, validate_model_relations


def load_evaluation_graph(
    path: Path,
    checkpoint: dict,
    mask_name: str,
    device: torch.device,
    filter_targets: bool = True,
):
    if not path.exists():
        raise FileNotFoundError(f"Evaluation graph not found: {path}")

    data = torch.load(path, map_location="cpu", weights_only=False)
    add_reverse_relationships(data)
    validate_model_relations(data)

    if not hasattr(data["transaction"], mask_name):
        raise AttributeError(f"Graph does not contain transaction.{mask_name}")
    target_mask = getattr(data["transaction"], mask_name).bool()
    if not target_mask.any():
        raise ValueError(f"Graph contains no targets in transaction.{mask_name}")

    stats = checkpoint.get("normalization_stats")
    if not stats:
        raise KeyError("Checkpoint is missing training normalization statistics")

    for node_type in data.node_types:
        if node_type not in stats:
            continue
        mean = stats[node_type]["mean"].float()
        std = stats[node_type]["std"].float().clamp_min(1e-12)
        data[node_type].x = (data[node_type].x.float() - mean) / std

    if filter_targets:
        filter_target_to_account_edges(data, target_mask)

    for node_type in data.node_types:
        store = data[node_type]
        for attribute in ("x", "y", "train_mask", "val_mask", "test_mask"):
            if hasattr(store, attribute):
                setattr(store, attribute, getattr(store, attribute).to(device))

    for edge_type in data.edge_types:
        store = data[edge_type]
        for attribute in ("edge_index", "edge_time"):
            if hasattr(store, attribute):
                setattr(store, attribute, getattr(store, attribute).to(device))

    return data, target_mask.to(device)


def filter_target_to_account_edges(data, target_mask: torch.Tensor):
    """Prevent target-period transaction features from updating account nodes."""
    target_mask = target_mask.bool()
    for relation in [
        ("transaction", "SENT_BY", "account"),
        ("transaction", "RECEIVED_BY", "account"),
    ]:
        store = data[relation]
        edge_index = store.edge_index
        keep = ~target_mask[edge_index[0]]
        store.edge_index = edge_index[:, keep]
        if hasattr(store, "edge_time"):
            store.edge_time = store.edge_time[keep]
    return data


def load_gat_model(checkpoint: dict, data, device: torch.device):
    model = create_gat_model(
        hidden_channels=checkpoint.get("hidden_channels", 32),
        heads=checkpoint.get("heads", 2),
        dropout=checkpoint.get("dropout", 0.30),
    ).to(device)

    with torch.no_grad():
        model(data.x_dict, data.edge_index_dict)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_mask(model, data, mask: torch.Tensor):
    logits = model(data.x_dict, data.edge_index_dict)
    indices = torch.where(mask)[0]
    probabilities = torch.sigmoid(logits[mask]).cpu().numpy()
    labels = data["transaction"].y[mask].cpu().numpy().astype(int)
    return indices.cpu().numpy(), labels, probabilities


def calculate_threshold_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def threshold_sweep(
    labels: np.ndarray,
    probabilities: np.ndarray,
    thresholds=None,
) -> list[dict[str, float | int]]:
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    return [
        calculate_threshold_metrics(labels, probabilities, float(threshold))
        for threshold in thresholds
    ]


def select_threshold(metrics: list[dict[str, float | int]]):
    if not metrics:
        raise ValueError("Cannot select a threshold from an empty sweep")
    return max(
        metrics,
        key=lambda row: (
            row["f1"],
            row["precision"],
            -row["false_positive"],
            row["threshold"],
        ),
    )


def calculate_ranking_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float | None]:
    if len(np.unique(labels)) < 2:
        return {"roc_auc": None, "pr_auc": None}
    return {
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
    }
