from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from app.services.neo4j_graph_service import get_transaction_context


ROOT = Path(__file__).resolve().parents[3]
GNN_DIR = ROOT / "model" / "gnn"
if str(GNN_DIR) not in sys.path:
    sys.path.insert(0, str(GNN_DIR))

from gat_evaluation import load_evaluation_graph, load_gat_model


CHECKPOINT_PATH = ROOT / "saved_models" / "gat_fraud.pt"
TRAIN_GRAPH_PATH = ROOT / "data" / "graphs" / "fingraph_train.pt"
VALIDATION_GRAPH_PATH = ROOT / "data" / "graphs" / "fingraph_val.pt"
TEST_GRAPH_PATH = ROOT / "data" / "graphs" / "fingraph_test.pt"
THRESHOLD_PATH = ROOT / "results" / "gat_selected_threshold.json"
TRAIN_END_STEP = 323
VALIDATION_END_STEP = 378


@lru_cache(maxsize=1)
def _load_explainer():
    required = (
        CHECKPOINT_PATH,
        TRAIN_GRAPH_PATH,
        VALIDATION_GRAPH_PATH,
        TEST_GRAPH_PATH,
        THRESHOLD_PATH,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing GAT explanation artifacts: " + ", ".join(missing))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    selected_threshold = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    if selected_threshold.get("test_set_used") is not False:
        raise ValueError("GAT threshold must be selected without test data")

    # Initialize the model with the training graph so explanations can be
    # requested for each temporal split without retaining three graphs in RAM.
    graph, _ = load_evaluation_graph(
        TRAIN_GRAPH_PATH,
        checkpoint,
        "train_mask",
        device,
        filter_targets=False,
    )
    model = load_gat_model(checkpoint, graph, device)
    del graph

    graph_index = torch.load(TEST_GRAPH_PATH, map_location="cpu", weights_only=False)
    transaction_store = graph_index["transaction"]
    transaction_ids = transaction_store.transaction_id
    transaction_index = {
        str(transaction_ref): index
        for index, transaction_ref in enumerate(transaction_ids)
    }
    transaction_splits = {}
    for index, transaction_ref in enumerate(transaction_ids):
        step = int(transaction_store.step[index].item())
        split_name = (
            "train" if step <= TRAIN_END_STEP
            else "validation" if step <= VALIDATION_END_STEP
            else "test"
        )
        transaction_splits[str(transaction_ref)] = split_name
    del graph_index
    return {
        "checkpoint": checkpoint,
        "device": device,
        "model": model,
        "transaction_index": transaction_index,
        "transaction_splits": transaction_splits,
        "threshold": float(selected_threshold["threshold"]),
    }


def _weights_for_target(attention: dict, edge_type: tuple, target_index: int):
    relation_attention = attention.get(edge_type)
    if relation_attention is None:
        return []
    edge_index = relation_attention["edge_index"]
    weights = relation_attention["weights"].mean(dim=1)
    positions = torch.where(edge_index[1] == target_index)[0]
    return [
        (int(edge_index[0, position]), float(weights[position].item()))
        for position in positions
    ]


def explain_gat_transaction(transaction_ref: str) -> dict[str, Any] | None:
    state = _load_explainer()
    transaction_ref = str(transaction_ref)
    if transaction_ref not in state["transaction_index"]:
        raise ValueError(
            "This transaction is outside the 100,000-row graph used by the GAT model."
        )
    split = state["transaction_splits"].get(transaction_ref)
    if split is None:
        raise ValueError("The transaction has no temporal split in the GAT graph.")

    context = get_transaction_context(str(transaction_ref))
    if context is None:
        return None

    graph_path, mask_name = {
        "train": (TRAIN_GRAPH_PATH, "train_mask"),
        "validation": (VALIDATION_GRAPH_PATH, "val_mask"),
        "test": (TEST_GRAPH_PATH, "test_mask"),
    }[split]
    graph, _ = load_evaluation_graph(
        graph_path,
        state["checkpoint"],
        mask_name,
        state["device"],
        filter_targets=(split != "train"),
    )
    transaction_index = {
        str(ref): node_index
        for node_index, ref in enumerate(graph["transaction"].transaction_id)
    }
    index = transaction_index.get(transaction_ref)
    if index is None:
        raise ValueError(f"Transaction '{transaction_ref}' is missing from its {split} graph.")

    model = state["model"]
    with torch.no_grad():
        logits, attentions = model.forward_with_attention(
            graph.x_dict,
            graph.edge_index_dict,
        )

    risk_score = float(torch.sigmoid(logits[index]).item())
    layer1 = attentions["layer1"]
    layer2 = attentions["layer2"]
    transaction_store = graph["transaction"]
    transaction_ids = transaction_store.transaction_id
    transaction_steps = transaction_store.step
    participants = []

    for participant in context["participants"]:
        role = participant["role"]
        account_ref = participant["account_ref"]
        direct_relation = "SENT" if role == "sender" else "RECEIVED"
        direct_edge_type = ("account", direct_relation, "transaction")
        direct_edges = graph[direct_edge_type].edge_index
        direct_positions = torch.where(direct_edges[1] == index)[0]
        if not len(direct_positions):
            continue

        account_index = int(direct_edges[0, direct_positions[0]].item())
        direct_weights = _weights_for_target(layer2, direct_edge_type, index)
        direct_weight = next(
            (weight for source_index, weight in direct_weights if source_index == account_index),
            0.0,
        )

        related_entities = []
        for relationship, node_type, reverse_relationship in (
            ("USES_DEVICE", "device", "REV_USES_DEVICE"),
            ("USES_IP", "ip", "REV_USES_IP"),
            ("USES_MERCHANT", "merchant", "REV_USES_MERCHANT"),
            ("LOGIN_FROM", "session", "REV_LOGIN_FROM"),
        ):
            forward_type = ("account", relationship, node_type)
            reverse_type = (node_type, reverse_relationship, "account")
            forward_edges = graph[forward_type].edge_index
            linked_positions = torch.where(forward_edges[0] == account_index)[0]
            entity_indices = set(forward_edges[1, linked_positions].tolist())
            entity_attention = _weights_for_target(layer1, reverse_type, account_index)
            for entity_index, weight in entity_attention:
                if entity_index not in entity_indices:
                    continue
                entity = next(
                    (item for item in participant["entities"] if item["relationship"] == relationship),
                    None,
                )
                if entity is not None:
                    related_entities.append({
                        "relationship": relationship,
                        "entity_type": entity["label"],
                        "entity_ref": str(entity["id"]),
                        "attention_weight": weight,
                        "candidate_count": len(entity_attention),
                    })

        history_edge_type = (
            ("transaction", "SENT_BY", "account")
            if role == "sender"
            else ("transaction", "RECEIVED_BY", "account")
        )
        historical = _weights_for_target(layer1, history_edge_type, account_index)
        historical.sort(key=lambda item: item[1], reverse=True)
        historical_transactions = [
            {
                "transaction_ref": str(transaction_ids[source_index]),
                "step": int(transaction_steps[source_index].item()),
                "attention_weight": weight,
                "candidate_count": len(historical),
            }
            for source_index, weight in historical[:5]
        ]

        participants.append({
            "role": role,
            "account_ref": account_ref,
            "direct_attention_weight": direct_weight,
            "direct_candidate_count": len(direct_weights),
            "related_entities": sorted(
                related_entities,
                key=lambda item: item["attention_weight"],
                reverse=True,
            ),
            "historical_transactions": historical_transactions,
        })

    if not participants:
        raise ValueError("No sender/receiver attention edges found for this transaction")

    return {
        "transaction_ref": context["transaction_ref"],
        "transaction_type": context["transaction_type"],
        "amount": context["amount"],
        "step": context["step"],
        "model_name": "GAT (experimental)",
        "model_version": "validation-selected checkpoint",
        "evaluation_period": split,
        "experimental": True,
        "risk_score": round(risk_score, 6),
        "decision_threshold": state["threshold"],
        "above_decision_threshold": risk_score >= state["threshold"],
        "participants": participants,
        "attention_note": (
            ("This is an in-sample training-period explanation: the checkpoint was fitted "
             "on these transactions. Attention is diagnostic, not independent evidence. "
             if split == "train" else
             f"This is a temporal {split}-period explanation from the corresponding graph split. ")
            + "Experimental GAT attention is a model diagnostic, not causal evidence. "
            "Weights are normalized within each relation type; do not compare across "
            "relation types. A single-candidate weight is 1.0 by normalization, "
            "not evidence of exceptional importance."
        ),
    }
