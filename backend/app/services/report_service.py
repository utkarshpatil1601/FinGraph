from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.entities import Alert, Transaction
from app.services.case_service import get_case, list_cases
from app.services.neo4j_graph_service import get_account_graph


def list_reportable_cases(db: Session, limit: int = 50):
    return list_cases(db, limit=limit)


def generate_case_report(db: Session, case_id: int) -> dict | None:
    case = get_case(db, case_id)
    if case is None:
        return None

    tx = case.transaction
    latest_assessment = None
    if tx is not None and tx.risk_assessments:
        latest_assessment = sorted(
            tx.risk_assessments, key=lambda a: a.assessed_at, reverse=True
        )[0]

    alerts: list[Alert] = []
    if tx is not None:
        alerts = list(
            db.scalars(
                select(Alert)
                .where(Alert.transaction_id == tx.id)
                .order_by(Alert.id.desc())
            ).all()
        )
    elif case.alert is not None:
        alerts = [case.alert]

    connected_accounts: set[str] = set()
    suspicious_entities: list[dict[str, str]] = []
    reasoning: list[str] = []

    if tx is not None:
        if tx.sender_account:
            connected_accounts.add(tx.sender_account)
        if tx.receiver_account:
            connected_accounts.add(tx.receiver_account)
        if tx.is_fraud:
            reasoning.append(
                f"Transaction {tx.transaction_ref} is flagged as fraud in the PaySim ledger."
            )
        if tx.amount >= 100000:
            reasoning.append(
                f"High-value {tx.transaction_type} transfer of {tx.amount:,.2f}."
            )

        # Gather counterparty accounts from PostgreSQL
        if case.account_ref:
            counterparties = db.scalars(
                select(Transaction)
                .where(
                    (Transaction.sender_account == case.account_ref)
                    | (Transaction.receiver_account == case.account_ref)
                )
                .limit(25)
            ).all()
            for row in counterparties:
                if row.sender_account:
                    connected_accounts.add(row.sender_account)
                if row.receiver_account:
                    connected_accounts.add(row.receiver_account)

    if latest_assessment is not None:
        reasoning.append(
            f"{latest_assessment.model_name} ({latest_assessment.model_version}) "
            f"scored transaction at {latest_assessment.risk_score * 100:.1f}% "
            f"({latest_assessment.risk_level} risk band)."
        )
        if latest_assessment.explanation:
            reasoning.append(latest_assessment.explanation)

    # Best-effort Neo4j enrichment for devices, IPs, and connected accounts
    target_account = case.account_ref or (tx.sender_account if tx else None)
    if target_account:
        try:
            graph = get_account_graph(target_account, transaction_limit=30)
            if graph is not None:
                for node in graph.get("nodes", []):
                    label = node.get("label")
                    props = node.get("properties", {})
                    node_id = str(props.get("id") or node.get("id"))
                    if label == "Account":
                        connected_accounts.add(node_id)
                    elif label in {"Device", "IP", "Session"}:
                        suspicious_entities.append(
                            {
                                "entity_type": label,
                                "entity_id": node_id,
                                "detail": f"Linked to {target_account} in Neo4j graph",
                            }
                        )
        except Exception:
            # Neo4j may be offline in local or test environments; keep report resilient
            pass

    if case.evidence_summary:
        reasoning.append(f"Investigator evidence: {case.evidence_summary}")

    if not reasoning:
        reasoning.append(
            "Manual investigation case opened for network and transaction review."
        )

    return {
        "report_ref": f"RPT-{case.case_ref}",
        "generated_at": datetime.now(timezone.utc),
        "case": case,
        "transaction": tx,
        "latest_assessment": latest_assessment,
        "alerts": alerts,
        "connected_accounts": sorted(connected_accounts)[:25],
        "suspicious_entities": suspicious_entities[:15],
        "reasoning": reasoning,
        "decision_summary": {
            "status": case.status,
            "priority": case.priority,
            "decision": case.decision,
            "decision_reason": case.decision_reason,
            "assigned_to": case.assigned_to,
            "decided_at": case.decided_at,
        },
    }
