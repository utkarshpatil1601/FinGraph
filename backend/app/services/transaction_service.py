from sqlalchemy import exists, or_, select
from sqlalchemy.orm import Session, selectinload

from app.models.entities import RiskAssessment, Transaction
from app.schemas.transaction import TransactionCreate


def list_transactions(
    db: Session,
    offset: int = 0,
    limit: int = 50,
    transaction_type: str | None = None,
    is_fraud: bool | None = None,
    search: str | None = None,
    gnn_scoreable: bool | None = None,
    has_assessment: bool | None = None,
):
    statement = (
        select(Transaction)
        .options(selectinload(Transaction.risk_assessments))
        .order_by(Transaction.id.desc())
        .offset(offset)
        .limit(limit)
    )

    if transaction_type:
        statement = statement.where(
            Transaction.transaction_type == transaction_type
        )

    if is_fraud is not None:
        statement = statement.where(Transaction.is_fraud == is_fraud)

    if search:
        # Prefix search lets PostgreSQL use the transaction/account indexes on
        # the full PaySim ledger instead of scanning millions of rows for an
        # arbitrary substring.
        pattern = f"{search.strip()}%"
        statement = statement.where(
            or_(
                Transaction.transaction_ref.like(pattern),
                Transaction.sender_account.like(pattern),
                Transaction.receiver_account.like(pattern),
            )
        )

    if gnn_scoreable is not None:
        statement = statement.where(Transaction.gnn_scoreable == gnn_scoreable)

    if has_assessment is not None:
        assessment_exists = exists(
            select(RiskAssessment.id).where(
                RiskAssessment.transaction_id == Transaction.id
            )
        )
        statement = statement.where(
            assessment_exists if has_assessment else ~assessment_exists
        )

    return list(db.scalars(statement).all())


def get_transaction(db: Session, transaction_id: int):
    statement = (
        select(Transaction)
        .options(selectinload(Transaction.risk_assessments))
        .where(Transaction.id == transaction_id)
    )
    return db.scalars(statement).first()


def create_transaction(db: Session, payload: TransactionCreate):
    transaction = Transaction(**payload.model_dump())
    db.add(transaction)
    db.commit()
    db.refresh(transaction)
    return transaction
