import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.db.postgres import SessionLocal
from app.models.entities import Alert, Transaction


def main():
    with SessionLocal() as db:
        transaction = Transaction(
            transaction_ref="TXN-CONSTRAINT-TEST-001",
            transaction_type="TRANSFER",
            amount=1.0,
            sender_account="CONSTRAINT-TEST-SENDER",
            receiver_account="CONSTRAINT-TEST-RECEIVER",
            transaction_step=1,
            is_fraud=False,
        )
        db.add(transaction)
        db.commit()
        db.refresh(transaction)
        transaction_id = transaction.id

    try:
        with SessionLocal() as db:
            first = Alert(
                transaction_id=transaction_id,
                title="Constraint test alert",
                severity="HIGH",
                status="OPEN",
            )
            db.add(first)
            db.commit()
            print("PASS: First active alert accepted.")

        with SessionLocal() as db:
            duplicate = Alert(
                transaction_id=transaction_id,
                title="Duplicate constraint test alert",
                severity="HIGH",
                status="OPEN",
            )
            db.add(duplicate)

            try:
                db.commit()
                raise AssertionError(
                    "Database unexpectedly accepted a duplicate active alert."
                )
            except IntegrityError:
                db.rollback()
                print("PASS: Duplicate active alert rejected.")

        with SessionLocal() as db:
            existing = db.scalar(
                select(Alert).where(
                    Alert.transaction_id == transaction_id
                )
            )
            existing.status = "RESOLVED"
            db.commit()

        with SessionLocal() as db:
            replacement = Alert(
                transaction_id=transaction_id,
                title="Replacement active test alert",
                severity="HIGH",
                status="OPEN",
            )
            db.add(replacement)
            db.commit()
            print("PASS: New active alert accepted after resolution.")

    finally:
        with SessionLocal() as db:
            db.query(Alert).filter(
                Alert.transaction_id == transaction_id
            ).delete(synchronize_session=False)
            db.query(Transaction).filter(
                Transaction.id == transaction_id
            ).delete(synchronize_session=False)
            db.commit()

        print("Cleanup complete: temporary test records removed.")


if __name__ == "__main__":
    main()
