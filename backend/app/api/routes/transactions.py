from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.postgres import get_db
from app.schemas.transaction import TransactionCreate, TransactionResponse
from app.services.gnn_inference_service import gnn_service
from app.services.transaction_service import (
    create_transaction,
    get_transaction,
    list_transactions,
)

router = APIRouter(prefix="/transactions", tags=["Transactions"])


@router.get("", response_model=list[TransactionResponse])
def read_transactions(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    transaction_type: str | None = None,
    is_fraud: bool | None = None,
    search: str | None = None,
    gnn_scoreable: bool | None = None,
    has_assessment: bool | None = None,
    db: Session = Depends(get_db),
):
    transactions = list_transactions(
        db,
        offset=offset,
        limit=limit,
        transaction_type=transaction_type,
        is_fraud=is_fraud,
        search=search,
        gnn_scoreable=gnn_scoreable,
        has_assessment=has_assessment,
    )
    for transaction in transactions:
        transaction.gnn_scoreable = gnn_service.can_score_transaction(
            transaction.transaction_ref
        )
    return transactions


@router.get("/{transaction_id}", response_model=TransactionResponse)
def read_transaction(
    transaction_id: int,
    db: Session = Depends(get_db),
):
    transaction = get_transaction(db, transaction_id)
    if transaction is None:
        raise HTTPException(status_code=404, detail="Transaction not found")
    transaction.gnn_scoreable = gnn_service.can_score_transaction(
        transaction.transaction_ref
    )
    return transaction


@router.post("", response_model=TransactionResponse, status_code=status.HTTP_201_CREATED)
def add_transaction(
    payload: TransactionCreate,
    db: Session = Depends(get_db),
):
    try:
        return create_transaction(db, payload)
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="A transaction with this reference already exists",
        )
