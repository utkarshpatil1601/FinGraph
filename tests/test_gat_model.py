import sys
from pathlib import Path

import torch
from torch_geometric.data import HeteroData

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "model" / "gnn"),
)

from gat_model import create_gat_model
from gnn_model import MODEL_RELATIONS, NODE_TYPES


def make_small_graph():
    graph = HeteroData()
    for node_type in NODE_TYPES:
        graph[node_type].x = torch.randn(3, 5)
    for edge_type in MODEL_RELATIONS:
        graph[edge_type].edge_index = torch.tensor([[0, 1], [1, 2]])
    return graph


def test_gat_outputs_transaction_logits_and_relation_attention():
    graph = make_small_graph()
    model = create_gat_model(hidden_channels=8, heads=2, dropout=0.0)
    logits, attention = model.forward_with_attention(
        graph.x_dict,
        graph.edge_index_dict,
    )

    assert logits.shape == (3,)
    assert set(attention) == {"layer1", "layer2"}
    assert set(attention["layer1"]) == set(MODEL_RELATIONS)
    for relation_weights in attention["layer1"].values():
        assert relation_weights["weights"].shape == (2, 2)


def test_gat_forward_returns_finite_logits():
    graph = make_small_graph()
    model = create_gat_model(hidden_channels=8, heads=2, dropout=0.0)
    logits = model(graph.x_dict, graph.edge_index_dict)

    assert logits.shape == (3,)
    assert torch.isfinite(logits).all()