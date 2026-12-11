from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.alert import AlertResponse
from app.schemas.transaction import TransactionResponse


CasePriority = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
CaseStatus = Literal["OPEN", "INVESTIGATING", "RESOLVED", "CLOSED"]
CaseDecision = Literal["PENDING", "FRAUD", "GENUINE", "NEEDS_REVIEW"]


class CaseCreate(BaseModel):
    case_ref: str | None = Field(default=None, min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=200)
    priority: CasePriority = "MEDIUM"
    assigned_to: str | None = Field(default=None, max_length=100)
    notes: str | None = None
    evidence_summary: str | None = None
    transaction_id: int | None = Field(default=None, gt=0)
    alert_id: int | None = Field(default=None, gt=0)
    account_ref: str | None = Field(default=None, max_length=100)


class CaseUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    priority: CasePriority | None = None
    status: CaseStatus | None = None
    assigned_to: str | None = Field(default=None, max_length=100)
    notes: str | None = None
    evidence_summary: str | None = None
    decision: CaseDecision | None = None
    decision_reason: str | None = None


class CaseResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    case_ref: str
    title: str
    priority: str
    status: str
    assigned_to: str | None
    notes: str | None
    transaction_id: int | None
    alert_id: int | None
    account_ref: str | None
    decision: str
    decision_reason: str | None
    evidence_summary: str | None
    decided_at: datetime | None
    created_at: datetime
    updated_at: datetime


class CaseDetailResponse(CaseResponse):
    transaction: TransactionResponse | None = None
    alert: AlertResponse | None = None
