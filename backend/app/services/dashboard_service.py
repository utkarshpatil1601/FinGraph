import json
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.entities import (
    Alert,
    InvestigationCase,
    RiskAssessment,
    Transaction,
)


ACTIVE_STATUSES = ("OPEN", "INVESTIGATING")
RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"


def get_dashboard_summary(db: Session) -> dict[str, int]:
    transaction_count = db.scalar(
        select(func.count()).select_from(Transaction)
    ) or 0
    fraud_labeled_transaction_count = db.scalar(
        select(func.count())
        .select_from(Transaction)
        .where(Transaction.is_fraud.is_(True))
    ) or 0
    open_alert_count = db.scalar(
        select(func.count())
        .select_from(Alert)
        .where(Alert.status.in_(ACTIVE_STATUSES))
    ) or 0
    high_risk_alert_count = db.scalar(
        select(func.count())
        .select_from(Alert)
        .where(
            Alert.status.in_(ACTIVE_STATUSES),
            Alert.severity == "HIGH",
        )
    ) or 0
    open_case_count = db.scalar(
        select(func.count())
        .select_from(InvestigationCase)
        .where(InvestigationCase.status.in_(ACTIVE_STATUSES))
    ) or 0

    return {
        "transaction_count": transaction_count,
        "fraud_labeled_transaction_count": fraud_labeled_transaction_count,
        "open_alert_count": open_alert_count,
        "high_risk_alert_count": high_risk_alert_count,
        "open_case_count": open_case_count,
    }


def _load_json_safe(path: Path, default):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


def get_dashboard_analytics(db: Session) -> dict:
    # 1. Transaction type breakdown
    type_rows = db.execute(
        select(
            Transaction.transaction_type,
            func.count(Transaction.id),
            func.coalesce(func.sum(Transaction.amount), 0.0),
        ).group_by(Transaction.transaction_type)
    ).all()
    type_breakdown = [
        {
            "type": row[0],
            "count": int(row[1]),
            "total_amount": float(row[2] or 0.0),
        }
        for row in type_rows
    ]

    # 2. Risk level breakdown
    risk_rows = db.execute(
        select(
            RiskAssessment.risk_level,
            func.count(RiskAssessment.id),
        ).group_by(RiskAssessment.risk_level)
    ).all()
    risk_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for level, count in risk_rows:
        risk_counts[str(level).upper()] = int(count)

    # 3. Alert status & severity breakdown
    alert_rows = db.execute(
        select(Alert.status, func.count(Alert.id)).group_by(Alert.status)
    ).all()
    alert_status_breakdown = {str(s): int(c) for s, c in alert_rows}

    # 4. Case decision & status breakdown
    case_status_rows = db.execute(
        select(InvestigationCase.status, func.count(InvestigationCase.id)).group_by(
            InvestigationCase.status
        )
    ).all()
    case_decision_rows = db.execute(
        select(InvestigationCase.decision, func.count(InvestigationCase.id)).group_by(
            InvestigationCase.decision
        )
    ).all()

    # 5. Real ML benchmark results from results/*.json
    comparison_raw = _load_json_safe(
        RESULTS_DIR / "phase2_model_comparison.json", {}
    )
    gat_raw = _load_json_safe(RESULTS_DIR / "gat_test_results.json", {})
    features_raw = _load_json_safe(
        RESULTS_DIR / "baseline_feature_importance.json", []
    )

    models_comp = dict(comparison_raw.get("models", {}))
    if gat_raw:
        gat_m = gat_raw.get("metrics_at_validation_selected_threshold", {})
        gat_ind = gat_raw.get("threshold_independent_metrics", {})
        models_comp["gat"] = {
            "accuracy": gat_m.get("accuracy", 0.0),
            "precision": gat_m.get("precision", 0.0),
            "recall": gat_m.get("recall", 0.0),
            "f1": gat_m.get("f1", 0.0),
            "roc_auc": gat_ind.get("roc_auc", 0.0),
            "pr_auc": gat_ind.get("pr_auc", 0.0),
        }

    return {
        "type_breakdown": type_breakdown,
        "risk_level_breakdown": risk_counts,
        "alert_status_breakdown": alert_status_breakdown,
        "case_status_breakdown": {
            str(s): int(c) for s, c in case_status_rows
        },
        "case_decision_breakdown": {
            str(d): int(c) for d, c in case_decision_rows
        },
        "model_comparison": models_comp,
        "top_features": features_raw[:8] if isinstance(features_raw, list) else [],
    }
