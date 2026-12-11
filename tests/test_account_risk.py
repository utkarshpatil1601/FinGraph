import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "backend"),
)

from app.db.base import Base
from app.models.entities import RiskAssessment, Transaction
from app.api.routes.risk_assessments import assess_account_risk
from app.schemas.account_risk import AccountRiskResponse
from app.services.risk_assessment_service import aggregate_account_risk
from app.services.risk_engine import classify_risk, threshold_for_risk_level


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    test_session = sessionmaker(bind=engine)
    with test_session() as session:
        yield session
    engine.dispose()


def add_transaction(db, transaction_ref, sender, receiver):
    transaction = Transaction(
        transaction_ref=transaction_ref,
        transaction_type="TRANSFER",
        amount=100.0,
        sender_account=sender,
        receiver_account=receiver,
    )
    db.add(transaction)
    db.flush()
    return transaction


def add_assessment(db, transaction, score, assessed_at, model_version="v1"):
    db.add(
        RiskAssessment(
            transaction_id=transaction.id,
            model_name="GraphSAGE",
            model_version=model_version,
            risk_score=score,
            risk_level=classify_risk(score),
            threshold=threshold_for_risk_level(classify_risk(score)),
            assessed_at=assessed_at,
        )
    )


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, "LOW"),
        (0.3999, "LOW"),
        (0.40, "MEDIUM"),
        (0.6999, "MEDIUM"),
        (0.70, "HIGH"),
        (1.0, "HIGH"),
    ],
)
def test_risk_band_boundaries(score, expected):
    assert classify_risk(score) == expected


@pytest.mark.parametrize("score", [-0.01, 1.01, float("nan"), float("inf")])
def test_risk_engine_rejects_invalid_scores(score):
    with pytest.raises(ValueError):
        classify_risk(score)


def test_account_risk_uses_latest_assessment_per_connected_transaction(db):
    first = add_transaction(db, "TXN-ACCOUNT-1", "ACCT-A", "ACCT-B")
    second = add_transaction(db, "TXN-ACCOUNT-2", "ACCT-C", "ACCT-A")
    unrelated = add_transaction(db, "TXN-UNRELATED", "ACCT-X", "ACCT-Y")
    now = datetime.now(timezone.utc)
    older = datetime(2026, 1, 1, tzinfo=timezone.utc)

    add_assessment(db, first, 0.85, older, "old")
    add_assessment(db, first, 0.35, now)
    add_assessment(db, second, 0.62, now)
    add_assessment(db, unrelated, 0.99, now)
    db.commit()

    result = aggregate_account_risk(db, "ACCT-A")

    assert result["risk_score"] == pytest.approx(0.62)
    assert result["risk_level"] == "MEDIUM"
    assert result["aggregation"] == "maximum_latest_transaction_risk"
    assert result["mean_transaction_risk"] == pytest.approx(0.485)
    assert result["connected_transaction_count"] == 2
    assert result["assessed_transaction_count"] == 2
    assert result["low_risk_transaction_count"] == 1
    assert result["medium_risk_transaction_count"] == 1
    assert result["high_risk_transaction_count"] == 0
    assert result["latest_assessed_at"] == now.replace(tzinfo=None)


def test_account_without_saved_assessments_returns_none(db):
    add_transaction(db, "TXN-UNASSESSED", "ACCT-A", "ACCT-B")
    db.commit()

    assert aggregate_account_risk(db, "ACCT-A") is None


def test_account_without_transactions_returns_none(db):
    assert aggregate_account_risk(db, "MISSING") is None


def test_account_risk_route_returns_schema_for_assessed_account(db):
    transaction = add_transaction(db, "TXN-ACCOUNT-ROUTE", "ACCT-A", "ACCT-B")
    add_assessment(
        db,
        transaction,
        0.72,
        datetime.now(timezone.utc),
    )
    db.commit()

    response = assess_account_risk("ACCT-A", db)

    assert AccountRiskResponse.model_validate(response).risk_level == "HIGH"


def test_account_risk_route_returns_404_without_assessment(db):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        assess_account_risk("MISSING", db)

    assert exc_info.value.status_code == 404