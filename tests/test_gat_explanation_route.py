import sys
from pathlib import Path

import pytest
from fastapi import HTTPException
from neo4j.exceptions import ServiceUnavailable

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "backend"),
)

from app.api.routes import graph
from app.schemas.gat_explanation import GATTransactionExplanationResponse
from app.services.neo4j_graph_service import Neo4jConfigurationError


def sample_explanation():
    return {
        "transaction_ref": "TXN-VAL-001",
        "transaction_type": "TRANSFER",
        "amount": 250.0,
        "step": 324,
        "model_name": "GAT (experimental)",
        "model_version": "validation-selected checkpoint",
        "evaluation_period": "validation",
        "experimental": True,
        "risk_score": 0.81,
        "decision_threshold": 0.95,
        "above_decision_threshold": False,
        "participants": [
            {
                "role": "sender",
                "account_ref": "ACCT-S",
                "direct_attention_weight": 1.0,
                "direct_candidate_count": 1,
                "related_entities": [
                    {
                        "relationship": "USES_DEVICE",
                        "entity_type": "Device",
                        "entity_ref": "DEV-1",
                        "attention_weight": 1.0,
                        "candidate_count": 1,
                    }
                ],
                "historical_transactions": [],
            }
        ],
        "attention_note": "Experimental model diagnostic.",
    }


def test_gat_explanation_route_returns_typed_experimental_result(monkeypatch):
    monkeypatch.setattr(
        graph,
        "explain_gat_transaction",
        lambda transaction_ref: sample_explanation(),
    )

    result = graph.read_gat_transaction_explanation("TXN-VAL-001")

    assert GATTransactionExplanationResponse.model_validate(result).experimental
    assert result["participants"][0]["related_entities"][0]["entity_ref"] == "DEV-1"


def test_gat_explanation_route_returns_404_for_missing_transaction(monkeypatch):
    monkeypatch.setattr(graph, "explain_gat_transaction", lambda _ref: None)

    with pytest.raises(HTTPException) as exc_info:
        graph.read_gat_transaction_explanation("MISSING")

    assert exc_info.value.status_code == 404


def test_gat_explanation_route_rejects_transactions_outside_model_graph(monkeypatch):
    def reject_non_validation(_ref):
        raise ValueError("This transaction is outside the 100,000-row graph used by the GAT model.")

    monkeypatch.setattr(graph, "explain_gat_transaction", reject_non_validation)

    with pytest.raises(HTTPException) as exc_info:
        graph.read_gat_transaction_explanation("TXN-OUTSIDE-001")

    assert exc_info.value.status_code == 422
    assert "outside the 100,000-row graph" in exc_info.value.detail


@pytest.mark.parametrize(
    "error",
    [
        ServiceUnavailable("offline"),
        Neo4jConfigurationError("missing config"),
        FileNotFoundError("missing GAT artifact"),
    ],
)
def test_gat_explanation_route_returns_503_when_dependencies_unavailable(
    monkeypatch,
    error,
):
    def unavailable(_ref):
        raise error

    monkeypatch.setattr(graph, "explain_gat_transaction", unavailable)

    with pytest.raises(HTTPException) as exc_info:
        graph.read_gat_transaction_explanation("TXN-VAL-001")

    assert exc_info.value.status_code == 503
