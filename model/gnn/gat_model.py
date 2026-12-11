from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import GATConv, HeteroConv

from gnn_model import MODEL_RELATIONS, NODE_TYPES


class FinGraphGAT(nn.Module):
    """Two-layer heterogeneous GAT for transaction fraud scoring."""

    def __init__(
        self,
        hidden_channels: int = 32,
        heads: int = 2,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.heads = heads
        self.dropout_rate = dropout

        self.input_projection = nn.ModuleDict({
            node_type: nn.LazyLinear(hidden_channels)
            for node_type in NODE_TYPES
        })

        self.conv1 = self._make_layer(hidden_channels, heads, dropout)
        self.conv2 = self._make_layer(hidden_channels, heads, dropout)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )

    @staticmethod
    def _make_layer(hidden_channels: int, heads: int, dropout: float) -> HeteroConv:
        return HeteroConv(
            {
                edge_type: GATConv(
                    (hidden_channels, hidden_channels),
                    hidden_channels,
                    heads=heads,
                    concat=False,
                    dropout=dropout,
                    add_self_loops=False,
                )
                for edge_type in MODEL_RELATIONS
            },
            aggr="sum",
        )

    def _project(self, x_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        return {
            node_type: self.input_projection[node_type](features)
            for node_type, features in x_dict.items()
        }

    def _activate(
        self,
        previous: dict[str, Tensor],
        updates: dict[str, Tensor],
        apply_dropout: bool,
    ) -> dict[str, Tensor]:
        result = {}
        for node_type, features in previous.items():
            updated = updates.get(node_type)
            combined = features if updated is None else features + updated
            activated = torch.relu(combined)
            result[node_type] = self.dropout(activated) if apply_dropout else activated
        return result

    def _classify(self, x_dict: dict[str, Tensor]) -> Tensor:
        return self.classifier(x_dict["transaction"]).squeeze(-1)

    def forward(
        self,
        x_dict: dict[str, Tensor],
        edge_index_dict: dict,
    ) -> Tensor:
        projected = self._project(x_dict)
        first_updates = self.conv1(projected, edge_index_dict)
        hidden = self._activate(projected, first_updates, apply_dropout=True)
        second_updates = self.conv2(hidden, edge_index_dict)
        output = self._activate(hidden, second_updates, apply_dropout=False)
        return self._classify(output)

    def forward_with_attention(
        self,
        x_dict: dict[str, Tensor],
        edge_index_dict: dict,
    ) -> tuple[Tensor, dict[str, dict]]:
        projected = self._project(x_dict)
        first_updates, first_attention = self._layer_with_attention(
            self.conv1,
            projected,
            edge_index_dict,
        )
        hidden = self._activate(projected, first_updates, apply_dropout=True)
        second_updates, second_attention = self._layer_with_attention(
            self.conv2,
            hidden,
            edge_index_dict,
        )
        output = self._activate(hidden, second_updates, apply_dropout=False)
        return self._classify(output), {
            "layer1": first_attention,
            "layer2": second_attention,
        }

    @staticmethod
    def _layer_with_attention(
        layer: HeteroConv,
        x_dict: dict[str, Tensor],
        edge_index_dict: dict,
    ) -> tuple[dict[str, Tensor], dict]:
        updates: dict[str, Tensor] = {}
        attention = {}

        for edge_type, convolution in zip(MODEL_RELATIONS, layer.convs.values()):
            edge_index = edge_index_dict.get(edge_type)
            if edge_index is None:
                continue

            source_type, _, target_type = edge_type
            output, (attended_edges, weights) = convolution(
                (x_dict[source_type], x_dict[target_type]),
                edge_index,
                return_attention_weights=True,
            )
            if target_type in updates:
                updates[target_type] = updates[target_type] + output
            else:
                updates[target_type] = output
            attention[edge_type] = {
                "edge_index": attended_edges,
                "weights": weights,
            }

        return updates, attention


def create_gat_model(
    hidden_channels: int = 32,
    heads: int = 2,
    dropout: float = 0.30,
) -> FinGraphGAT:
    return FinGraphGAT(
        hidden_channels=hidden_channels,
        heads=heads,
        dropout=dropout,
    )