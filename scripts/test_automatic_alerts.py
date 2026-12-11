
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "backend"),
)

from app.db.base import Base
from app.models.entities import Alert, Transaction
from app.services.alert_service import create_automatic_high_risk_alert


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
        transaction_ref="TXN-ALERT-TEST-001",
        transaction_type="TRANSFER",
        amount=1000.0,
        sender_account="TEST-SENDER",
        receiver_account="TEST-RECEIVER",
        transaction_step=1,
        is_fraud=False,
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


def create_high_alert(db, transaction_id):
    return create_automatic_high_risk_alert(
        db=db,
        transaction_id=transaction_id,
        risk_score=0.91,
        model_name="GraphSAGE",
        model_version="v1",
    )


def test_high_risk_creates_open_alert(db, transaction):
    alert = create_high_alert(db, transaction.id)

    assert alert is not None
    assert alert.severity == "HIGH"
    assert alert.status == "OPEN"

    db.commit()
    assert len(db.scalars(select(Alert)).all()) == 1


@pytest.mark.parametrize("active_status", ["OPEN", "INVESTIGATING"])
def test_active_alert_prevents_duplicate(db, transaction, active_status):
    existing = Alert(
        transaction_id=transaction.id,
        title="Existing alert",
        severity="HIGH",
        status=active_status,
    )
    db.add(existing)
    db.commit()

    duplicate = create_high_alert(db, transaction.id)

    assert duplicate is None
    assert len(db.scalars(select(Alert)).all()) == 1


@pytest.mark.parametrize("closed_status", ["RESOLVED", "DISMISSED"])
def test_closed_alert_allows_new_alert(db, transaction, closed_status):
    existing = Alert(
        transaction_id=transaction.id,
        title="Previous alert",
        severity="HIGH",
        status=closed_status,
    )
    db.add(existing)
    db.commit()

    new_alert = create_high_alert(db, transaction.id)

    assert new_alert is not None
    assert new_alert.status == "OPEN"

    db.commit()
    assert len(db.scalars(select(Alert)).all()) == 2


def test_missing_transaction_does_not_create_alert(db):
    result = create_high_alert(db, transaction_id=999999)

    assert result is None
    assert len(db.scalars(select(Alert)).all()) == 0
