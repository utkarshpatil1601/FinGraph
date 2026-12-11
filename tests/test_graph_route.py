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
from app.schemas.account_graph import AccountGraphResponse
from app.services.neo4j_graph_service import Neo4jConfigurationError


def test_account_graph_route_returns_bounded_graph(monkeypatch):
    expected = {
        "account_ref": "ACCT-1",
        "nodes": [
            {"id": "Account:ACCT-1", "label": "Account", "properties": {}},
            {"id": "Transaction:TXN-1", "label": "Transaction", "properties": {"amount": 10.0}},
        ],
        "edges": [
            {"id": "SENT:ACCT-1:TXN-1", "source": "Account:ACCT-1", "target": "Transaction:TXN-1", "type": "SENT"},
        ],
        "connected_transaction_count": 12,
        "returned_transaction_count": 5,
        "truncated": True,
    }

    def fake_graph(account_ref, transaction_limit):
        assert account_ref == "ACCT-1"
        assert transaction_limit == 5
        return expected

    monkeypatch.setattr(graph, "get_account_graph", fake_graph)
    response = graph.read_account_graph("ACCT-1", limit=5)

    assert AccountGraphResponse.model_validate(response).truncated is True


def test_account_graph_route_returns_404_for_unknown_account(monkeypatch):
    monkeypatch.setattr(graph, "get_account_graph", lambda *_args, **_kwargs: None)

    with pytest.raises(HTTPException) as exc_info:
        graph.read_account_graph("MISSING", limit=5)

    assert exc_info.value.status_code == 404


@pytest.mark.parametrize(
    "error",
    [ServiceUnavailable("offline"), Neo4jConfigurationError("missing config")],
)
def test_account_graph_route_returns_503_when_graph_store_unavailable(
    monkeypatch, error
):
    def unavailable(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(graph, "get_account_graph", unavailable)

    with pytest.raises(HTTPException) as exc_info:
        graph.read_account_graph("ACCT-1", limit=5)

    assert exc_info.value.status_code == 503