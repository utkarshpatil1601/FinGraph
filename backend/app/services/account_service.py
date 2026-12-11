from sqlalchemy import or_, select
from sqlalchemy.orm import Session, selectinload

from app.models.entities import Alert, InvestigationCase, Transaction


def list_accounts(
    db: Session,
    search: str | None = None,
    offset: int = 0,
    limit: int = 50,
) -> list[dict]:
    stmt = select(Transaction).order_by(Transaction.id.desc()).limit(2500)
    if search:
        pattern = f"%{search.strip()}%"
        stmt = (
            select(Transaction)
            .where(
                or_(
                    Transaction.sender_account.ilike(pattern),
                    Transaction.receiver_account.ilike(pattern),
                )
            )
            .order_by(Transaction.id.desc())
            .limit(2500)
        )

    rows = db.scalars(stmt).all()
    agg: dict[str, dict] = {}

    def ensure_entry(ref: str) -> dict:
        if ref not in agg:
            agg[ref] = {
                "account_ref": ref,
                "sent_count": 0,
                "received_count": 0,
                "total_tx_count": 0,
                "total_sent_amount": 0.0,
                "total_received_amount": 0.0,
                "fraud_tx_count": 0,
                "latest_step": None,
            }
        return agg[ref]

    search_lower = search.strip().lower() if search else None

    for tx in rows:
        if tx.sender_account and (
            not search_lower or search_lower in tx.sender_account.lower()
        ):
            entry = ensure_entry(tx.sender_account)
            entry["sent_count"] += 1
            entry["total_tx_count"] += 1
            entry["total_sent_amount"] += float(tx.amount or 0.0)
            if tx.is_fraud:
                entry["fraud_tx_count"] += 1
            if tx.transaction_step is not None:
                entry["latest_step"] = max(
                    entry["latest_step"] or 0, tx.transaction_step
                )

        if tx.receiver_account and (
            not search_lower or search_lower in tx.receiver_account.lower()
        ):
            entry = ensure_entry(tx.receiver_account)
            entry["received_count"] += 1
            entry["total_tx_count"] += 1
            entry["total_received_amount"] += float(tx.amount or 0.0)
            if tx.is_fraud:
                entry["fraud_tx_count"] += 1
            if tx.transaction_step is not None:
                entry["latest_step"] = max(
                    entry["latest_step"] or 0, tx.transaction_step
                )

    accounts = sorted(
        agg.values(),
        key=lambda item: (item["fraud_tx_count"], item["total_tx_count"]),
        reverse=True,
    )
    return accounts[offset : offset + limit]


def get_account_detail(db: Session, account_ref: str) -> dict | None:
    txs = list(
        db.scalars(
            select(Transaction)
            .options(selectinload(Transaction.risk_assessments))
            .where(
                or_(
                    Transaction.sender_account == account_ref,
                    Transaction.receiver_account == account_ref,
                )
            )
            .order_by(Transaction.id.desc())
            .limit(100)
        ).all()
    )

    if not txs:
        return None

    sent_count = 0
    received_count = 0
    total_sent = 0.0
    total_received = 0.0
    fraud_count = 0
    tx_ids = []

    for tx in txs:
        tx_ids.append(tx.id)
        if tx.sender_account == account_ref:
            sent_count += 1
            total_sent += float(tx.amount or 0.0)
        if tx.receiver_account == account_ref:
            received_count += 1
            total_received += float(tx.amount or 0.0)
        if tx.is_fraud:
            fraud_count += 1

    alerts = list(
        db.scalars(
            select(Alert)
            .where(Alert.transaction_id.in_(tx_ids))
            .order_by(Alert.id.desc())
            .limit(20)
        ).all()
    )

    cases = list(
        db.scalars(
            select(InvestigationCase)
            .where(
                or_(
                    InvestigationCase.account_ref == account_ref,
                    InvestigationCase.transaction_id.in_(tx_ids),
                )
            )
            .order_by(InvestigationCase.id.desc())
            .limit(20)
        ).all()
    )

    return {
        "account_ref": account_ref,
        "sent_count": sent_count,
        "received_count": received_count,
        "total_tx_count": len(txs),
        "total_sent_amount": total_sent,
        "total_received_amount": total_received,
        "fraud_tx_count": fraud_count,
        "recent_transactions": txs[:25],
        "alerts": alerts,
        "cases": cases,
    }
