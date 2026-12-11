from pydantic import BaseModel


class FraudRingCandidate(BaseModel):
    candidate_id: str
    shared_entity_type: str
    shared_entity_ref: str
    account_refs: list[str]
    account_count: int
    internal_transfer_count: int
    internal_transfer_volume: float
    first_transfer_step: int | None
    last_transfer_step: int | None
    signal_score: int
    signals: list[str]


class FraudRingCandidateResponse(BaseModel):
    candidates: list[FraudRingCandidate]
    returned_count: int
    min_accounts: int
    min_internal_transfers: int
    scoring_note: str
    uses_fraud_labels: bool