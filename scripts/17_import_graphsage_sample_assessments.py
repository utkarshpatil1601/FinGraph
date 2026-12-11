"""Persist batched GraphSAGE scores for train and validation sample rows."""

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


PREDICTIONS_PATH = ROOT / "reports" / "graphsage_sample_predictions.csv"
VERSION_BY_SPLIT = {
    "train": "v1-in-sample",
    "validation": "v1-validation",
}
BATCH_SIZE = 1_000


def main() -> None:
    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(PREDICTIONS_PATH)

    inserted = skipped = 0
    with PREDICTIONS_PATH.open("r", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        with SessionLocal() as db:
            batch: list[dict[str, str]] = []

            def persist(rows: list[dict[str, str]]) -> tuple[int, int]:
                refs = [row["transaction_id"] for row in rows]
                transactions = {
                    tx.transaction_ref: tx
                    for tx in db.scalars(
                        select(Transaction).where(Transaction.transaction_ref.in_(refs))
                    ).all()
                }
                versions = set(VERSION_BY_SPLIT.values())
                existing = set(
                    db.execute(
                        select(RiskAssessment.transaction_id, RiskAssessment.model_version)
                        .join(Transaction, RiskAssessment.transaction_id == Transaction.id)
                        .where(
                            Transaction.transaction_ref.in_(refs),
                            RiskAssessment.model_name == "GraphSAGE",
                            RiskAssessment.model_version.in_(versions),
                        )
                    ).all()
                )

                mappings = []
                skipped_count = 0
                for row in rows:
                    tx = transactions.get(row["transaction_id"])
                    if tx is None:
                        raise ValueError(f"Transaction missing from ledger: {row['transaction_id']}")
                    version = VERSION_BY_SPLIT[row["split"]]
                    if (tx.id, version) in existing:
                        skipped_count += 1
                        continue
                    score = float(row["fraud_probability"])
                    risk_level = classify_risk(score)
                    split = row["split"]
                    explanation = (
                        "GraphSAGE training-period score; in-sample because this transaction "
                        "was part of model fitting. Do not interpret as held-out performance."
                        if split == "train"
                        else "Saved out-of-sample GraphSAGE score for the temporal validation "
                        "period (steps 324-378). Its label was not used to fit the model."
                    )
                    mappings.append({
                        "transaction_id": tx.id,
                        "model_name": "GraphSAGE",
                        "model_version": version,
                        "risk_score": score,
                        "risk_level": risk_level,
                        "threshold": threshold_for_risk_level(risk_level),
                        "explanation": explanation,
                    })

                if mappings:
                    db.bulk_insert_mappings(RiskAssessment, mappings)
                    db.commit()
                return len(mappings), skipped_count

            for row in reader:
                batch.append(row)
                if len(batch) == BATCH_SIZE:
                    added, already = persist(batch)
                    inserted += added
                    skipped += already
                    batch = []
                    print(f"Saved {inserted:,}; already present {skipped:,}.", flush=True)
            if batch:
                added, already = persist(batch)
                inserted += added
                skipped += already

    print(f"Inserted {inserted:,}; already present {skipped:,}.", flush=True)


if __name__ == "__main__":
    main()
