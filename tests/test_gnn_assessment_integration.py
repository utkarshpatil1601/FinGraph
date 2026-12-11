import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "backend"),
)

from app.db.base import Base
from app.models.entities import Alert, RiskAssessment, Transaction
from app.api.routes import risk_assessments


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestSession = sessionmaker(bind=engine)

    with TestSession() as session:
        yield session

    engine.dispose()


@pytest.fixture
def transaction(db):
    item = Transaction(
        transaction_ref="TXN-GNN-TEST-001",
        transaction_type="TRANSFER",
        amount=1000.0,
        sender_account="SENDER-001",
        receiver_account="RECEIVER-001",
        transaction_step=1,
        is_fraud=False,
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


def mock_prediction(monkeypatch, risk_level, score):
    def fake_predict(transaction_ref):
        assert transaction_ref == "TXN-GNN-TEST-001"
        return {
            "model_name": "GraphSAGE",
            "model_version": "v1",
            "risk_score": score,
            "risk_level": risk_level,
        }

    monkeypatch.setattr(
        risk_assessments.gnn_service,
        "predict_transaction",
        fake_predict,
    )


def test_high_risk_saves_assessment_and_alert(
    db, transaction, monkeypatch
):
    mock_prediction(monkeypatch, "HIGH", 0.91)

    assessment = risk_assessments.assess_transaction_with_gnn(
        transaction.id, db
    )

    assert assessment.risk_level == "HIGH"
    assert assessment.risk_score == pytest.approx(0.91)

    saved_assessments = db.scalars(
        select(RiskAssessment)
    ).all()
    saved_alerts = db.scalars(select(Alert)).all()

    assert len(saved_assessments) == 1
    assert len(saved_alerts) == 1
    assert saved_alerts[0].transaction_id == transaction.id
    assert saved_alerts[0].severity == "HIGH"
    assert saved_alerts[0].status == "OPEN"


@pytest.mark.parametrize(
    ("risk_level", "score"),
    [("LOW", 0.20), ("MEDIUM", 0.60)],
)
def test_low_and_medium_risk_do_not_create_alerts(
    db, transaction, monkeypatch, risk_level, score
):
    mock_prediction(monkeypatch, risk_level, score)

    assessment = risk_assessments.assess_transaction_with_gnn(
        transaction.id, db
    )

    assert assessment.risk_level == risk_level
    assert db.scalar(select(RiskAssessment)) is not None
    assert db.scalar(select(Alert)) is None


def test_assessment_and_alert_roll_back_together_on_commit_failure(
    db, transaction, monkeypatch
):
    mock_prediction(monkeypatch, "HIGH", 0.91)

    def fail_commit(session):
        raise RuntimeError("Simulated database commit failure")

    event.listen(db, "before_commit", fail_commit)

    try:
        with pytest.raises(
            RuntimeError,
            match="Simulated database commit failure",
        ):
            risk_assessments.assess_transaction_with_gnn(
                transaction.id, db
            )
    finally:
        event.remove(db, "before_commit", fail_commit)

    assert db.scalar(select(RiskAssessment)) is None
    assert db.scalar(select(Alert)) is None


def test_missing_transaction_returns_404(db):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        risk_assessments.assess_transaction_with_gnn(
            999999, db
        )

    assert exc_info.value.status_code == 404
