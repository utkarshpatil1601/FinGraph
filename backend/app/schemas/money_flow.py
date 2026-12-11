from pydantic import BaseModel


class MoneyFlowTransfer(BaseModel):
    transaction_ref: str
    source_account: str
    target_account: str
    amount: float
    step: int


class MoneyFlowPath(BaseModel):
    account_refs: list[str]
    transfers: list[MoneyFlowTransfer]
    hop_count: int
    total_amount: float
    first_step: int
    last_step: int
    max_step_gap: int


class MoneyFlowResponse(BaseModel):
    origin_account: str
    max_hops: int
    max_step_gap: int
    min_transfer_amount: float
    paths: list[MoneyFlowPath]
    returned_path_count: int
    truncated: bool
    note: str