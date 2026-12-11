"""Import saved out-of-sample GraphSAGE test scores into the review ledger."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from sqlalchemy import select

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db.postgres import SessionLocal  # noqa: E402
from app.models.entities import RiskAssessment, Transaction  # noqa: E402
from app.services.risk_engine import classify_risk, threshold_for_risk_level  # noqa: E402


PREDICTIONS_PATH = ROOT / "reports" / "graphsage_test_predictions.csv"
MODEL_VERSION = "v1-holdout"
BATCH_SIZE = 2_000


def main() -> None:
    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Run model/gnn/evaluate.py first: {PREDICTIONS_PATH}"
        )

    inserted = 0
    skipped = 0
    with PREDICTIONS_PATH.open("r", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        with SessionLocal() as db:
            rows: list[dict[str, str]] = []

            def persist(batch: list[dict[str, str]]) -> tuple[int, int]:
                refs = [row["transaction_id"] for row in batch]
                transactions = {
                    tx.transaction_ref: tx
                    for tx in db.scalars(
                        select(Transaction).where(
                            Transaction.transaction_ref.in_(refs)
                        )
                    ).all()
                }
                existing = set(
                    db.scalars(
                        select(RiskAssessment.transaction_id)
                        .join(
                            Transaction,
                            RiskAssessment.transaction_id == Transaction.id,
                        )
                        .where(
                            Transaction.transaction_ref.in_(refs),
                            RiskAssessment.model_name == "GraphSAGE",
                            RiskAssessment.model_version == MODEL_VERSION,
                        )
                    ).all()
                )

                mappings = []
                skipped_count = 0
                for row in batch:
                    tx = transactions.get(row["transaction_id"])
                    if tx is None:
                        raise ValueError(
                            f"Transaction missing from ledger: {row['transaction_id']}"
                        )
                    if tx.id in existing:
                        skipped_count += 1
                        continue

                    score = float(row["fraud_probability"])
                    risk_level = classify_risk(score)
                    label_text = "fraud" if row["is_fraud"] == "1" else "genuine"
                    mappings.append(
                        {
                            "transaction_id": tx.id,
                            "model_name": "GraphSAGE",
                            "model_version": MODEL_VERSION,
                            "risk_score": score,
                            "risk_level": risk_level,
                            "threshold": threshold_for_risk_level(risk_level),
                            "explanation": (
                                "Saved out-of-sample GraphSAGE score for the "
                                "temporal test period (steps 379-741). The "
                                f"retrospective PaySim reference label is {label_text}; "
                                "the label did not determine this score."
                            ),
                        }
                    )

                if mappings:
                    db.bulk_insert_mappings(RiskAssessment, mappings)
                    db.commit()
                return len(mappings), skipped_count

            for row in reader:
                rows.append(row)
                if len(rows) == BATCH_SIZE:
                    new_count, skipped_count = persist(rows)
                    inserted += new_count
                    skipped += skipped_count
                    rows = []
                    print(
                        f"Imported {inserted:,}; already present {skipped:,}.",
                        flush=True,
                    )

            if rows:
                new_count, skipped_count = persist(rows)
                inserted += new_count
                skipped += skipped_count

    print(f"GraphSAGE holdout assessments inserted: {inserted:,}")
    print(f"Already present: {skipped:,}")


if __name__ == "__main__":
    main()
