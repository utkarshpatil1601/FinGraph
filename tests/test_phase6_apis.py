import sys
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "backend"),
)

from app.db.base import Base
from app.db.postgres import get_db
from app.main import app
from app.models.entities import Alert, RiskAssessment, Transaction
from app.api.routes import transactions as transaction_routes


@pytest.fixture
def client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestingSessionLocal() as db:
        tx = Transaction(
            transaction_ref="TXN-PHASE6-001",
            transaction_type="TRANSFER",
            amount=250000.0,
            sender_account="C1001",
            receiver_account="C2002",
            transaction_step=12,
            is_fraud=True,
        )
        db.add(tx)
        db.flush()
        db.add(
            RiskAssessment(
                transaction_id=tx.id,
                model_name="GraphSAGE",
                model_version="v1",
                risk_score=0.92,
                risk_level="HIGH",
                threshold=0.7,
                explanation="High-risk transfer pattern.",
            )
        )
        db.add(
            Alert(
                transaction_id=tx.id,
                title="High-risk transfer",
                severity="HIGH",
                status="OPEN",
                description="Auto-flagged by GNN",
            )
        )
        db.commit()

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    engine.dispose()


def test_accounts_list_and_detail(client):
    res = client.get("/api/v1/accounts")
    assert res.status_code == 200
    accounts = res.json()
    refs = {a["account_ref"] for a in accounts}
    assert "C1001" in refs
    assert "C2002" in refs

    detail = client.get("/api/v1/accounts/C1001")
    assert detail.status_code == 200
    body = detail.json()
    assert body["account_ref"] == "C1001"
    assert body["sent_count"] == 1
    assert body["fraud_tx_count"] == 1
    assert len(body["recent_transactions"]) == 1
    assert len(body["alerts"]) == 1


def test_account_risk_endpoint_returns_saved_transaction_assessment(client):
    response = client.get("/api/v1/accounts/C1001/risk-assessment")

    assert response.status_code == 200
    body = response.json()
    assert body["account_ref"] == "C1001"
    assert body["risk_level"] == "HIGH"
    assert body["assessed_transaction_count"] == 1


def test_transaction_ledger_reports_gnn_graph_eligibility(client, monkeypatch):
    monkeypatch.setattr(
        transaction_routes.gnn_service,
        "can_score_transaction",
        lambda transaction_ref: transaction_ref == "TXN-PHASE6-001",
    )

    response = client.get("/api/v1/transactions")

    assert response.status_code == 200
    assert response.json()[0]["gnn_scoreable"] is True


def test_case_lifecycle_and_report_generation(client):
    alerts = client.get("/api/v1/alerts").json()
    assert len(alerts) == 1
    alert_id = alerts[0]["id"]

    # Create case from alert
    create_res = client.post(
        "/api/v1/cases",
        json={
            "title": "Investigate C1001 transfer",
            "priority": "HIGH",
            "assigned_to": "Analyst A",
            "alert_id": alert_id,
            "evidence_summary": "Shared device pattern observed.",
        },
    )
    assert create_res.status_code == 201
    case = create_res.json()
    assert case["status"] == "OPEN"
    assert case["decision"] == "PENDING"
    assert case["account_ref"] == "C1001"
    case_id = case["id"]

    # Update case with decision -> should resolve case & alert
    update_res = client.put(
        f"/api/v1/cases/{case_id}",
        json={
            "decision": "FRAUD",
            "decision_reason": "Confirmed mule account chain.",
            "notes": "Escalated to compliance.",
        },
    )
    assert update_res.status_code == 200
    updated = update_res.json()
    assert updated["decision"] == "FRAUD"
    assert updated["status"] == "RESOLVED"
    assert updated["decided_at"] is not None

    # Generate report
    report_res = client.get(f"/api/v1/reports/{case_id}")
    assert report_res.status_code == 200
    report = report_res.json()
    assert report["report_ref"].startswith("RPT-")
    assert report["transaction"]["transaction_ref"] == "TXN-PHASE6-001"
    assert report["latest_assessment"]["risk_level"] == "HIGH"
    assert "C1001" in report["connected_accounts"]
    assert report["decision_summary"]["decision"] == "FRAUD"


def test_dashboard_analytics_and_auth(client):
    analytics_res = client.get("/api/v1/dashboard/analytics")
    assert analytics_res.status_code == 200
    data = analytics_res.json()
    assert data["risk_level_breakdown"]["HIGH"] == 1
    assert len(data["type_breakdown"]) == 1
    assert "random_forest" in data["model_comparison"]

    login_res = client.post(
        "/api/v1/auth/login",
        json={"username": "utkarsh", "password": "demo"},
    )
    assert login_res.status_code == 200
    assert login_res.json()["user"]["username"] == "utkarsh"
