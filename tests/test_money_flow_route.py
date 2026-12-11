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
from app.schemas.money_flow import MoneyFlowResponse
from app.services.money_flow_service import MONEY_FLOW_QUERY
from app.services.neo4j_graph_service import Neo4jConfigurationError


def sample_result():
    return {
        "origin_account": "ACCT-A",
        "max_hops": 3,
        "max_step_gap": 24,
        "min_transfer_amount": 0.0,
        "paths": [{
            "account_refs": ["ACCT-A", "ACCT-B"],
            "transfers": [{
                "transaction_ref": "TXN-1",
                "source_account": "ACCT-A",
                "target_account": "ACCT-B",
                "amount": 250.0,
                "step": 100,
            }],
            "hop_count": 1,
            "total_amount": 250.0,
            "first_step": 100,
            "last_step": 100,
            "max_step_gap": 0,
        }],
        "returned_path_count": 1,
        "truncated": False,
        "note": "Traces transfer structure only.",
    }


def test_money_flow_route_returns_typed_paths_and_forwards_filters(monkeypatch):
    captured = {}

    def fake_trace(**kwargs):
        captured.update(kwargs)
        return sample_result()

    monkeypatch.setattr(graph, "get_money_flows", fake_trace)
    result = graph.read_money_flows(
        "ACCT-A",
        max_hops=2,
        max_step_gap=8,
        min_transfer_amount=100.0,
        limit=5,
    )

    assert MoneyFlowResponse.model_validate(result).paths[0].transfers[0].transaction_ref == "TXN-1"
    assert captured == {
        "account_ref": "ACCT-A",
        "max_hops": 2,
        "max_step_gap": 8,
        "min_transfer_amount": 100.0,
        "limit": 5,
    }


def test_money_flow_route_returns_404_for_missing_account(monkeypatch):
    monkeypatch.setattr(graph, "get_money_flows", lambda **_kwargs: None)

    with pytest.raises(HTTPException) as exc_info:
        graph.read_money_flows("MISSING")

    assert exc_info.value.status_code == 404


@pytest.mark.parametrize("error", [
    ServiceUnavailable("offline"),
    Neo4jConfigurationError("missing config"),
])
def test_money_flow_route_returns_503_when_graph_store_unavailable(monkeypatch, error):
    def unavailable(**_kwargs):
        raise error

    monkeypatch.setattr(graph, "get_money_flows", unavailable)
    with pytest.raises(HTTPException) as exc_info:
        graph.read_money_flows("ACCT-A")

    assert exc_info.value.status_code == 503


def test_money_flow_route_returns_422_for_invalid_service_bounds(monkeypatch):
    def invalid(**_kwargs):
        raise ValueError("max_hops must be between 1 and 4")

    monkeypatch.setattr(graph, "get_money_flows", invalid)
    with pytest.raises(HTTPException) as exc_info:
        graph.read_money_flows("ACCT-A", max_hops=4)

    assert exc_info.value.status_code == 422


def test_money_flow_query_uses_transfer_graph_without_fraud_labels():
    assert "CONNECTED_TO" in MONEY_FLOW_QUERY
    assert "transaction_id" in MONEY_FLOW_QUERY
    assert "isFraud" not in MONEY_FLOW_QUERY