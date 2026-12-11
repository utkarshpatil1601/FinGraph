from fastapi import APIRouter, HTTPException, Query
from neo4j.exceptions import DriverError, Neo4jError

from app.schemas.account_graph import AccountGraphResponse
from app.schemas.gat_explanation import GATTransactionExplanationResponse
from app.schemas.money_flow import MoneyFlowResponse
from app.services.gat_explanation_service import explain_gat_transaction
from app.services.money_flow_service import get_money_flows
from app.services.neo4j_graph_service import (
    Neo4jConfigurationError,
    get_account_graph,
)


router = APIRouter(prefix="/graph", tags=["Graph"])


@router.get("/account/{account_ref}", response_model=AccountGraphResponse)
def read_account_graph(
    account_ref: str,
    limit: int = Query(default=50, ge=1, le=100),
):
    try:
        graph = get_account_graph(account_ref, transaction_limit=limit)
    except (DriverError, Neo4jError, Neo4jConfigurationError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Graph database is unavailable or not configured",
        ) from exc

    if graph is None:
        raise HTTPException(status_code=404, detail="Account not found")

    return graph


@router.get(
    "/transaction/{transaction_ref}/gat-explanation",
    response_model=GATTransactionExplanationResponse,
)
def read_gat_transaction_explanation(transaction_ref: str):
    try:
        explanation = explain_gat_transaction(transaction_ref)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (DriverError, Neo4jError, Neo4jConfigurationError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Experimental GAT explanation or graph data is unavailable",
        ) from exc

    if explanation is None:
        raise HTTPException(status_code=404, detail="Transaction not found in graph store")

    return explanation


@router.get(
    "/account/{account_ref}/money-flows",
    response_model=MoneyFlowResponse,
)
def read_money_flows(
    account_ref: str,
    max_hops: int = Query(default=3, ge=1, le=4),
    max_step_gap: int = Query(default=24, ge=0, le=741),
    min_transfer_amount: float = Query(default=0.0, ge=0.0),
    limit: int = Query(default=20, ge=1, le=50),
):
    try:
        paths = get_money_flows(
            account_ref=account_ref,
            max_hops=max_hops,
            max_step_gap=max_step_gap,
            min_transfer_amount=min_transfer_amount,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (DriverError, Neo4jError, Neo4jConfigurationError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Graph database is unavailable or not configured",
        ) from exc

    if paths is None:
        raise HTTPException(status_code=404, detail="Account not found")

    return paths