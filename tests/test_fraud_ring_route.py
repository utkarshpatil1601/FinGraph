import sys
from pathlib import Path

import pytest
from fastapi import HTTPException
from neo4j.exceptions import ServiceUnavailable

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "backend"),
)

from app.api.routes import fraud
from app.services.neo4j_graph_service import Neo4jConfigurationError
from app.services.fraud_ring_service import RING_CANDIDATE_QUERY


def test_ring_candidates_route_returns_heuristic_groups(monkeypatch):
    expected = {
        "candidates": [{
            "candidate_id": "DEVICE:DEV-1",
            "shared_entity_type": "DEVICE",
            "shared_entity_ref": "DEV-1",
            "account_refs": ["ACCT-A", "ACCT-B"],
            "account_count": 2,
            "internal_transfer_count": 1,
            "internal_transfer_volume": 125.0,
            "first_transfer_step": 14,
            "last_transfer_step": 14,
            "signal_score": 30,
            "signals": [
                "2 accounts share this device",
                "1 transfers occurred within the candidate group",
            ],
        }],
        "returned_count": 1,
        "min_accounts": 2,
        "min_internal_transfers": 1,
        "scoring_note": "Heuristic, not a fraud probability.",
        "uses_fraud_labels": False,
    }
    captured = {}

    def fake_get_candidates(**kwargs):
        captured.update(kwargs)
        return expected

    monkeypatch.setattr(fraud, "get_fraud_ring_candidates", fake_get_candidates)
    result = fraud.read_ring_candidates(limit=12, min_accounts=3, min_internal_transfers=2)

    assert result == expected
    assert captured == {"limit": 12, "min_accounts": 3, "min_internal_transfers": 2}


@pytest.mark.parametrize("error", [
    ServiceUnavailable("offline"),
    Neo4jConfigurationError("missing config"),
])
def test_ring_candidates_route_returns_503_when_graph_unavailable(monkeypatch, error):
    def unavailable(**_kwargs):
        raise error

    monkeypatch.setattr(fraud, "get_fraud_ring_candidates", unavailable)
    with pytest.raises(HTTPException) as exc_info:
        fraud.read_ring_candidates()

    assert exc_info.value.status_code == 503


def test_candidate_query_uses_shared_entity_and_transfer_signals_only():
    assert "USES_DEVICE" in RING_CANDIDATE_QUERY
    assert "USES_IP" in RING_CANDIDATE_QUERY
    assert "CONNECTED_TO" in RING_CANDIDATE_QUERY
    assert "isFraud" not in RING_CANDIDATE_QUERY