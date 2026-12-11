import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import HeteroData

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "model" / "gnn"),
)

from gat_evaluation import (
    calculate_threshold_metrics,
    load_evaluation_graph,
    select_threshold,
    threshold_sweep,
)
from gnn_model import MODEL_RELATIONS, NODE_TYPES


def test_threshold_selection_uses_f1_then_precision_then_false_positives():
    candidates = [
        {"threshold": 0.4, "f1": 0.5, "precision": 0.5, "false_positive": 4},
        {"threshold": 0.6, "f1": 0.5, "precision": 0.75, "false_positive": 1},
        {"threshold": 0.7, "f1": 0.5, "precision": 0.75, "false_positive": 0},
    ]

    assert select_threshold(candidates)["threshold"] == 0.7


def test_threshold_metrics_reports_confusion_counts():
    result = calculate_threshold_metrics(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.8, 0.6, 0.9]),
        0.5,
    )

    assert result["true_negative"] == 1
    assert result["false_positive"] == 1
    assert result["false_negative"] == 0
    assert result["true_positive"] == 2


def test_threshold_sweep_is_deterministic_and_does_not_need_test_data():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.8, 0.6, 0.9])

    result = threshold_sweep(labels, probabilities, thresholds=[0.5, 0.7])

    assert [row["threshold"] for row in result] == [0.5, 0.7]
    assert select_threshold(result)["threshold"] == 0.5


def test_validation_graph_filter_removes_validation_target_account_updates(tmp_path):
    graph = HeteroData()
    for node_type in NODE_TYPES:
        graph[node_type].x = torch.ones(3, 2)
    graph["transaction"].y = torch.tensor([0, 1, 0])
    graph["transaction"].val_mask = torch.tensor([False, True, False])
    graph["transaction"].transaction_id = ["TX-0", "TX-1", "TX-2"]
    for edge_type in MODEL_RELATIONS:
        graph[edge_type].edge_index = torch.tensor([[0, 1], [1, 2]])
    graph["transaction", "SENT_BY", "account"].edge_time = torch.tensor([1, 2])
    graph["transaction", "RECEIVED_BY", "account"].edge_time = torch.tensor([1, 2])
    path = tmp_path / "validation.pt"
    torch.save(graph, path)
    stats = {
        node_type: {"mean": torch.zeros(2), "std": torch.ones(2)}
        for node_type in NODE_TYPES
    }

    loaded, mask = load_evaluation_graph(
        path,
        {"normalization_stats": stats},
        "val_mask",
        torch.device("cpu"),
    )

    assert mask.tolist() == [False, True, False]
    sent_by = loaded[("transaction", "SENT_BY", "account")].edge_index
    assert 1 not in sent_by[0].tolist()
    assert loaded[("transaction", "SENT_BY", "account")].edge_time.tolist() == [1]