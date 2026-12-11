from fastapi import APIRouter, HTTPException, Query
from neo4j.exceptions import DriverError, Neo4jError

from app.schemas.fraud_ring import FraudRingCandidateResponse
from app.services.fraud_ring_service import get_fraud_ring_candidates
from app.services.neo4j_graph_service import Neo4jConfigurationError


router = APIRouter(prefix="/fraud", tags=["Fraud Analysis"])


@router.get("/ring-candidates", response_model=FraudRingCandidateResponse)
def read_ring_candidates(
    limit: int = Query(default=50, ge=1, le=100),
    min_accounts: int = Query(default=2, ge=2, le=20),
    min_internal_transfers: int = Query(default=0, ge=0, le=1000),
):
    try:
        return get_fraud_ring_candidates(
            limit=limit,
            min_accounts=min_accounts,
            min_internal_transfers=min_internal_transfers,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (DriverError, Neo4jError, Neo4jConfigurationError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Graph database is unavailable or not configured",
        ) from exc