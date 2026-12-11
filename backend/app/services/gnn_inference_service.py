
from pathlib import Path
from typing import Any
from copy import deepcopy

import torch

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model.gnn.gnn_model import (
    FinGraphGraphSAGE,
    add_reverse_relationships,
    validate_model_relations,
)
from app.services.risk_engine import classify_risk


BASE_DIR = Path(__file__).resolve().parents[3]
GRAPH_PATH = BASE_DIR / "data" / "graphs" / "fingraph_test.pt"
CHECKPOINT_PATH = BASE_DIR / "saved_models" / "gnn_fraud.pt"


class GNNInferenceService:
    """Loads the trained FinGraph GNN and graph once for reuse."""

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.checkpoint = None
        self.graph = None
        self.model = None
        self.x_dict = None
        self.edge_index_dict = None
        self.transaction_index = {}

        self._load_model()

    def _load_model(self):
        if not GRAPH_PATH.exists():
            raise FileNotFoundError(f"GNN graph not found: {GRAPH_PATH}")

        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(
                f"GNN checkpoint not found: {CHECKPOINT_PATH}"
            )

        print("Loading FinGraph GNN checkpoint...")
        self.checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=False,
        )

        print("Loading FinGraph graph...")
        self.graph = torch.load(
            GRAPH_PATH,
            map_location="cpu",
            weights_only=False,
        )

        add_reverse_relationships(self.graph)
        validate_model_relations(self.graph)

        # Cache transaction IDs for constant-time lookups.
        transaction_ids = self.graph["transaction"].transaction_id
        self.transaction_index = {
            str(transaction_id): index
            for index, transaction_id in enumerate(transaction_ids)
        }

        # Preserve raw graph features; normalize separate tensors only once.
        normalization_stats = self.checkpoint["normalization_stats"]
        self.x_dict = {}

        for node_type in self.graph.node_types:
            features = self.graph[node_type].x.float()

            if node_type in normalization_stats:
                mean = normalization_stats[node_type]["mean"].float()
                std = normalization_stats[node_type]["std"].float()

                # Avoid division by zero for constant features.
                std = std.clamp_min(1e-12)
                features = (features - mean) / std

            self.x_dict[node_type] = features.to(self.device)

        # Cache graph edges on the inference device.
        self.edge_index_dict = {
            relation: self.graph[relation].edge_index.to(self.device)
            for relation in self.graph.edge_types
        }

        hidden_channels = self.checkpoint.get("hidden_channels", 32)
        dropout = self.checkpoint.get("dropout", 0.30)

        self.model = FinGraphGraphSAGE(
            hidden_channels=hidden_channels,
            dropout=dropout,
        ).to(self.device)

        self.model.eval()

        # Initialize LazyLinear layers before loading trained weights.
        with torch.no_grad():
            self.model(self.x_dict, self.edge_index_dict)

        self.model.load_state_dict(self.checkpoint["model_state_dict"])
        self.model.eval()

        print("FinGraph GNN loaded successfully.")
        print(f"Device: {self.device}")
        print(f"Transactions: {len(self.transaction_index)}")
        print("Features normalized and cached once.")



    def predict_transaction(self, transaction_ref: str) -> dict[str, Any]:
        transaction_ref = str(transaction_ref)

        index = self.transaction_index.get(transaction_ref)
        if index is None:
            raise ValueError(
                f"Transaction '{transaction_ref}' not found in GNN graph."
            )

        # Clone the graph so the cached graph remains unchanged.
        inference_graph = deepcopy(self.graph)

        # Match the evaluation filtering for this target transaction.
        target_mask = torch.zeros(
            inference_graph["transaction"].num_nodes,
            dtype=torch.bool,
        )
        target_mask[index] = True

        for relation in [
            ("transaction", "SENT_BY", "account"),
            ("transaction", "RECEIVED_BY", "account"),
        ]:
            edge_index = inference_graph[relation].edge_index
            keep = ~target_mask[edge_index[0]]

            inference_graph[relation].edge_index = edge_index[:, keep]

            if hasattr(inference_graph[relation], "edge_time"):
                inference_graph[relation].edge_time = (
                    inference_graph[relation].edge_time[keep]
                )

        # Use cached normalized node features and the filtered edges.
        edge_index_dict = {
            relation: inference_graph[relation].edge_index.to(self.device)
            for relation in inference_graph.edge_types
        }

        with torch.no_grad():
            logits = self.model(self.x_dict, edge_index_dict)
            probability = torch.sigmoid(logits[index]).item()

        risk_level = classify_risk(probability)

        return {
            "transaction_ref": transaction_ref,
            "transaction_index": index,
            "risk_score": round(probability, 6),
            "risk_level": risk_level,
            "model_name": "GraphSAGE",
            "model_version": "v1",
        }

    def can_score_transaction(self, transaction_ref: str) -> bool:
        """Whether this reference belongs to the graph used for inference."""
        return str(transaction_ref) in self.transaction_index


# One service instance per Python process.
gnn_service = GNNInferenceService()
