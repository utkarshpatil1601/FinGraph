from typing import Any

from pydantic import BaseModel


class GraphNodeResponse(BaseModel):
    id: str
    label: str
    properties: dict[str, Any]


class GraphEdgeResponse(BaseModel):
    id: str
    source: str
    target: str
    type: str


class AccountGraphResponse(BaseModel):
    account_ref: str
    nodes: list[GraphNodeResponse]
    edges: list[GraphEdgeResponse]
    connected_transaction_count: int
    returned_transaction_count: int
    truncated: bool