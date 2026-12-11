
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.models.entities import RiskAssessment, Transaction
from app.schemas.risk_assessment import RiskAssessmentCreate
from app.services.risk_engine import classify_risk


def create_assessment(
    db: Session,
    transaction_id: int,
    payload: RiskAssessmentCreate,
    commit: bool = True,
):
    transaction = db.get(Transaction, transaction_id)

    if transaction is None:
        return None

    assessment = RiskAssessment(
        transaction_id=transaction_id,
        **payload.model_dump(),
    )

    db.add(assessment)

    if commit:
        db.commit()
        db.refresh(assessment)
    else:
        db.flush()

    return assessment


def list_assessments(db: Session, transaction_id: int):
    transaction = db.get(Transaction, transaction_id)

    if transaction is None:
        return None

    statement = (
        select(RiskAssessment)
        .where(RiskAssessment.transaction_id == transaction_id)
        .order_by(
            RiskAssessment.assessed_at.desc(),
            RiskAssessment.id.desc(),
        )
    )

    return list(db.scalars(statement).all())


def aggregate_account_risk(db: Session, account_ref: str):
    """Aggregate the latest assessment for each transaction linked to an account."""
    transaction_ids = list(
        db.scalars(
            select(Transaction.id).where(
                or_(
                    Transaction.sender_account == account_ref,
                    Transaction.receiver_account == account_ref,
                )
            )
        ).all()
    )

    if not transaction_ids:
        return None

    assessments = db.scalars(
        select(RiskAssessment)
        .where(RiskAssessment.transaction_id.in_(transaction_ids))
        .order_by(RiskAssessment.assessed_at.desc(), RiskAssessment.id.desc())
    ).all()

    latest_by_transaction = {}
    for assessment in assessments:
        latest_by_transaction.setdefault(assessment.transaction_id, assessment)

    if not latest_by_transaction:
        return None

    latest = list(latest_by_transaction.values())
    scores = [assessment.risk_score for assessment in latest]
    risk_score = max(scores)
    risk_levels = [classify_risk(score) for score in scores]

    return {
        "account_ref": account_ref,
        "risk_score": risk_score,
        "risk_level": classify_risk(risk_score),
        "aggregation": "maximum_latest_transaction_risk",
        "mean_transaction_risk": sum(scores) / len(scores),
        "connected_transaction_count": len(transaction_ids),
        "assessed_transaction_count": len(latest),
        "low_risk_transaction_count": risk_levels.count("LOW"),
        "medium_risk_transaction_count": risk_levels.count("MEDIUM"),
        "high_risk_transaction_count": risk_levels.count("HIGH"),
        "latest_assessed_at": max(
            assessment.assessed_at for assessment in latest
        ),
    }
