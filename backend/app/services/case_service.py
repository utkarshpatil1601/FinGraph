from datetime import datetime, timezone
import uuid

from sqlalchemy import or_, select
from sqlalchemy.orm import Session, selectinload

from app.models.entities import Alert, InvestigationCase, Transaction
from app.schemas.case import CaseCreate, CaseUpdate


def _generate_case_ref() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"CASE-{stamp}-{suffix}"


def list_cases(
    db: Session,
    status: str | None = None,
    priority: str | None = None,
    decision: str | None = None,
    search: str | None = None,
    offset: int = 0,
    limit: int = 50,
) -> list[InvestigationCase]:
    stmt = select(InvestigationCase).order_by(InvestigationCase.id.desc())

    if status:
        stmt = stmt.where(InvestigationCase.status == status)
    if priority:
        stmt = stmt.where(InvestigationCase.priority == priority)
    if decision:
        stmt = stmt.where(InvestigationCase.decision == decision)
    if search:
        pattern = f"%{search.strip()}%"
        stmt = stmt.where(
            or_(
                InvestigationCase.case_ref.ilike(pattern),
                InvestigationCase.title.ilike(pattern),
                InvestigationCase.account_ref.ilike(pattern),
                InvestigationCase.assigned_to.ilike(pattern),
            )
        )

    return list(db.scalars(stmt.offset(offset).limit(limit)).all())


def get_case(db: Session, case_id: int) -> InvestigationCase | None:
    stmt = (
        select(InvestigationCase)
        .options(
            selectinload(InvestigationCase.transaction).selectinload(
                Transaction.risk_assessments
            ),
            selectinload(InvestigationCase.alert),
        )
        .where(InvestigationCase.id == case_id)
    )
    return db.scalars(stmt).first()


def create_case(db: Session, payload: CaseCreate) -> InvestigationCase:
    transaction_id = payload.transaction_id
    alert_id = payload.alert_id
    account_ref = payload.account_ref

    if alert_id is not None:
        alert = db.get(Alert, alert_id)
        if alert is None:
            raise ValueError("Alert not found")
        if transaction_id is None:
            transaction_id = alert.transaction_id
        if alert.status == "OPEN":
            alert.status = "INVESTIGATING"

    if transaction_id is not None:
        tx = db.get(Transaction, transaction_id)
        if tx is None:
            raise ValueError("Transaction not found")
        if not account_ref and tx.sender_account:
            account_ref = tx.sender_account

    case_ref = payload.case_ref or _generate_case_ref()
    case = InvestigationCase(
        case_ref=case_ref,
        title=payload.title,
        priority=payload.priority,
        status="OPEN",
        assigned_to=payload.assigned_to,
        notes=payload.notes,
        evidence_summary=payload.evidence_summary,
        transaction_id=transaction_id,
        alert_id=alert_id,
        account_ref=account_ref,
        decision="PENDING",
    )
    db.add(case)
    db.commit()
    db.refresh(case)
    return case


def update_case(
    db: Session, case_id: int, payload: CaseUpdate
) -> InvestigationCase | None:
    case = get_case(db, case_id)
    if case is None:
        return None

    updates = payload.model_dump(exclude_unset=True)
    for field, value in updates.items():
        setattr(case, field, value)

    if "decision" in updates and updates["decision"] != "PENDING":
        case.decided_at = datetime.now(timezone.utc)
        if "status" not in updates and case.status in {"OPEN", "INVESTIGATING"}:
            if updates["decision"] in {"FRAUD", "GENUINE"}:
                case.status = "RESOLVED"
            elif updates["decision"] == "NEEDS_REVIEW":
                case.status = "INVESTIGATING"

        if case.alert_id is not None:
            alert = db.get(Alert, case.alert_id)
            if alert is not None and alert.status in {"OPEN", "INVESTIGATING"}:
                if updates["decision"] == "FRAUD":
                    alert.status = "RESOLVED"
                elif updates["decision"] == "GENUINE":
                    alert.status = "DISMISSED"

    db.commit()
    db.refresh(case)
    return get_case(db, case_id)
