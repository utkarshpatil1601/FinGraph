import os
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "backend")
)

from app.db.postgres import SessionLocal
from app.models.entities import Alert, Transaction


@pytest.mark.postgres
def test_active_alert_unique_index():
    transaction_ref = f"TXN-PG-TEST-{uuid4().hex[:12]}"
    transaction_id = None

    try:
        with SessionLocal() as db:
            transaction = Transaction(
                transaction_ref=transaction_ref,
                transaction_type="TRANSFER",
                amount=1.0,
                sender_account="PG-TEST-SENDER",
                receiver_account="PG-TEST-RECEIVER",
                transaction_step=1,
                is_fraud=False,
            )
            db.add(transaction)
            db.commit()
            db.refresh(transaction)
            transaction_id = transaction.id

        with SessionLocal() as db:
            db.add(
                Alert(
                    transaction_id=transaction_id,
                    title="PostgreSQL constraint test",
                    severity="HIGH",
                    status="OPEN",
                )
            )
            db.commit()

        with SessionLocal() as db:
            db.add(
                Alert(
                    transaction_id=transaction_id,
                    title="Duplicate PostgreSQL constraint test",
                    severity="HIGH",
                    status="OPEN",
                )
            )
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()

        with SessionLocal() as db:
            alert = db.scalar(
                select(Alert).where(
                    Alert.transaction_id == transaction_id
                )
            )
            assert alert is not None
            alert.status = "RESOLVED"
            db.commit()

        with SessionLocal() as db:
            db.add(
                Alert(
                    transaction_id=transaction_id,
                    title="Replacement PostgreSQL constraint test",
                    severity="HIGH",
                    status="OPEN",
                )
            )
            db.commit()

        with SessionLocal() as db:
            alerts = db.scalars(
                select(Alert).where(
                    Alert.transaction_id == transaction_id
                )
            ).all()
            assert len(alerts) == 2
            assert {alert.status for alert in alerts} == {
                "RESOLVED", "OPEN"
            }

    finally:
        if transaction_id is not None:
            with SessionLocal() as db:
                db.query(Alert).filter(
                    Alert.transaction_id == transaction_id
                ).delete(synchronize_session=False)
                db.query(Transaction).filter(
                    Transaction.id == transaction_id
                ).delete(synchronize_session=False)
                db.commit()
