from datetime import datetime

from pydantic import BaseModel, ConfigDict


class AccountRiskResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    account_ref: str
    risk_score: float
    risk_level: str
    aggregation: str
    mean_transaction_risk: float
    connected_transaction_count: int
    assessed_transaction_count: int
    low_risk_transaction_count: int
    medium_risk_transaction_count: int
    high_risk_transaction_count: int
    latest_assessed_at: datetime