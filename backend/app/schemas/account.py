from pydantic import BaseModel

from app.schemas.alert import AlertResponse
from app.schemas.case import CaseResponse
from app.schemas.transaction import TransactionResponse


class AccountSummaryItem(BaseModel):
    account_ref: str
    sent_count: int
    received_count: int
    total_tx_count: int
    total_sent_amount: float
    total_received_amount: float
    fraud_tx_count: int
    latest_step: int | None = None


class AccountDetailResponse(BaseModel):
    account_ref: str
    sent_count: int
    received_count: int
    total_tx_count: int
    total_sent_amount: float
    total_received_amount: float
    fraud_tx_count: int
    recent_transactions: list[TransactionResponse] = []
    alerts: list[AlertResponse] = []
    cases: list[CaseResponse] = []
