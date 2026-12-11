import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "backend"),
)

from app.db.base import Base
from app.models.entities import Alert, InvestigationCase, Transaction
from app.services.dashboard_service import get_dashboard_summary


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    test_session = sessionmaker(bind=engine)
    with test_session() as session:
        yield session
    engine.dispose()


def test_dashboard_summary_counts_current_records(db):
    transactions = [
        Transaction(
            transaction_ref=f"TXN-DASH-{index}",
            transaction_type="TRANSFER",
            amount=100.0,
            sender_account=f"S-{index}",
            receiver_account=f"R-{index}",
            is_fraud=index == 1,
        )
        for index in range(3)
    ]
    db.add_all(transactions)
    db.flush()

    db.add_all(
        [
            Alert(
                transaction_id=transactions[0].id,
                title="Open high risk",
                severity="HIGH",
                status="OPEN",
            ),
            Alert(
                transaction_id=transactions[1].id,
                title="Investigating medium risk",
                severity="MEDIUM",
                status="INVESTIGATING",
            ),
            Alert(
                transaction_id=transactions[2].id,
                title="Resolved high risk",
                severity="HIGH",
                status="RESOLVED",
            ),
            InvestigationCase(
                case_ref="CASE-DASH-OPEN",
                title="Open case",
                status="OPEN",
            ),
            InvestigationCase(
                case_ref="CASE-DASH-CLOSED",
                title="Closed case",
                status="RESOLVED",
            ),
        ]
    )
    db.commit()

    assert get_dashboard_summary(db) == {
        "transaction_count": 3,
        "fraud_labeled_transaction_count": 1,
        "open_alert_count": 2,
        "high_risk_alert_count": 1,
        "open_case_count": 1,
    }


def test_dashboard_summary_returns_zeroes_for_empty_database(db):
    assert get_dashboard_summary(db) == {
        "transaction_count": 0,
        "fraud_labeled_transaction_count": 0,
        "open_alert_count": 0,
        "high_risk_alert_count": 0,
        "open_case_count": 0,
    }