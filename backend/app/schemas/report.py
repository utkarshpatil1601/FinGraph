from datetime import datetime
from typing import Any

from pydantic import BaseModel

from app.schemas.alert import AlertResponse
from app.schemas.case import CaseResponse
from app.schemas.transaction import RiskAssessmentSummary, TransactionResponse


class ReportSuspiciousEntity(BaseModel):
    entity_type: str
    entity_id: str
    detail: str


class InvestigationReportResponse(BaseModel):
    report_ref: str
    generated_at: datetime
    case: CaseResponse
    transaction: TransactionResponse | None = None
    latest_assessment: RiskAssessmentSummary | None = None
    alerts: list[AlertResponse] = []
    connected_accounts: list[str] = []
    suspicious_entities: list[ReportSuspiciousEntity] = []
    reasoning: list[str] = []
    decision_summary: dict[str, Any]
