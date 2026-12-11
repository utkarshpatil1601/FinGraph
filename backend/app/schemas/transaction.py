from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class TransactionCreate(BaseModel):
    transaction_ref: str = Field(min_length=1, max_length=100)
    transaction_type: str = Field(min_length=1, max_length=30)
    amount: float = Field(ge=0)
    sender_account: str | None = Field(default=None, max_length=100)
    receiver_account: str | None = Field(default=None, max_length=100)
    transaction_step: int | None = Field(default=None, ge=0)
    is_fraud: bool | None = None


class RiskAssessmentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    model_name: str
    model_version: str
    risk_score: float
    risk_level: str
    threshold: float
    assessed_at: datetime
    explanation: str | None = None


class TransactionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    transaction_ref: str
    transaction_type: str
    amount: float
    sender_account: str | None
    receiver_account: str | None
    transaction_step: int | None
    is_fraud: bool | None
    created_at: datetime
    risk_assessments: list[RiskAssessmentSummary] = []
    gnn_scoreable: bool = False
