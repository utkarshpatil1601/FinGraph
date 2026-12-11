"""Idempotently add three transparent PaySim cases for a project walkthrough."""

from __future__ import annotations

import sys
from pathlib import Path

from sqlalchemy import select

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db.postgres import SessionLocal  # noqa: E402
from app.models.entities import (  # noqa: E402
    InvestigationCase,
    RiskAssessment,
    Transaction,
)


CASE_SPECS = [
    {
        "case_ref": "DEMO-REVIEW-FRAUD-001",
        "transaction_ref": "TXN006358380",
        "title": "Review PaySim fraud-labelled transaction",
        "priority": "HIGH",
        "notes": "Demo case: inspect the account graph and recorded flow, then record an analyst decision.",
    },
    {
        "case_ref": "DEMO-REVIEW-GENUINE-001",
        "transaction_ref": "TXN006357996",
        "title": "Review genuine-labelled transaction flagged MEDIUM",
        "priority": "MEDIUM",
        "notes": "Demo case: compare the model signal with the PaySim reference label; this illustrates a false-positive review.",
    },
    {
        "case_ref": "DEMO-REVIEW-AMBIGUOUS-001",
        "transaction_ref": "TXN006362469",
        "title": "Review account exposure and transaction context",
        "priority": "MEDIUM",
        "notes": "Demo case: examine the account-level aggregate and neighborhood before deciding.",
    },
]


def main() -> None:
    created = 0
    already_present = 0
    with SessionLocal() as db:
        for spec in CASE_SPECS:
            existing_case = db.scalar(
                select(InvestigationCase).where(
                    InvestigationCase.case_ref == spec["case_ref"]
                )
            )
            if existing_case is not None:
                already_present += 1
                continue

            transaction = db.scalar(
                select(Transaction).where(
                    Transaction.transaction_ref == spec["transaction_ref"]
                )
            )
            if transaction is None:
                raise ValueError(
                    f"Missing demo transaction {spec['transaction_ref']}"
                )

            assessment = db.scalar(
                select(RiskAssessment)
                .where(RiskAssessment.transaction_id == transaction.id)
                .order_by(
                    RiskAssessment.assessed_at.desc(),
                    RiskAssessment.id.desc(),
                )
            )
            if assessment is None:
                raise ValueError(
                    f"Missing saved GNN assessment for {spec['transaction_ref']}"
                )

            label = "fraud" if transaction.is_fraud else "genuine"
            evidence = (
                f"PaySim reference label: {label}. Saved model assessment: "
                f"{assessment.risk_score:.1%} ({assessment.risk_level}) "
                f"from {assessment.model_name} {assessment.model_version}. "
                "The label is retrospective dataset ground truth; the case "
                "decision remains pending for analyst review."
            )
            db.add(
                InvestigationCase(
                    case_ref=spec["case_ref"],
                    title=spec["title"],
                    priority=spec["priority"],
                    status="OPEN",
                    assigned_to="Analyst Utkarsh",
                    notes=spec["notes"],
                    transaction_id=transaction.id,
                    account_ref=transaction.sender_account,
                    decision="PENDING",
                    evidence_summary=evidence,
                )
            )
            db.commit()
            created += 1
            print(
                f"Created {spec['case_ref']} for {spec['transaction_ref']} "
                f"({assessment.risk_score:.1%}, {assessment.risk_level}, "
                f"PaySim label: {label}).",
                flush=True,
            )

    print(f"Created {created} cases; {already_present} already existed.")


if __name__ == "__main__":
    main()
