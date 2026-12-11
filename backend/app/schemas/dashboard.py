from pydantic import BaseModel


class DashboardSummaryResponse(BaseModel):
    transaction_count: int
    fraud_labeled_transaction_count: int
    open_alert_count: int
    high_risk_alert_count: int
    open_case_count: int