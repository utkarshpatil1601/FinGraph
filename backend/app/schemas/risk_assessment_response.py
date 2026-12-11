from datetime import datetime

from pydantic import BaseModel, ConfigDict


class RiskAssessmentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    transaction_id: int
    model_name: str
    model_version: str
    risk_score: float
    risk_level: str
    threshold: float
    explanation: str | None
    assessed_at: datetime
