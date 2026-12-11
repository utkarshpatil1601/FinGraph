from pydantic import BaseModel


class AttentionEvidence(BaseModel):
    relationship: str
    entity_type: str
    entity_ref: str
    attention_weight: float
    candidate_count: int


class HistoricalAttention(BaseModel):
    transaction_ref: str
    step: int
    attention_weight: float
    candidate_count: int


class ParticipantAttention(BaseModel):
    role: str
    account_ref: str
    direct_attention_weight: float
    direct_candidate_count: int
    related_entities: list[AttentionEvidence]
    historical_transactions: list[HistoricalAttention]


class GATTransactionExplanationResponse(BaseModel):
    transaction_ref: str
    transaction_type: str
    amount: float
    step: int
    model_name: str
    model_version: str
    evaluation_period: str
    experimental: bool
    risk_score: float
    decision_threshold: float
    above_decision_threshold: bool
    participants: list[ParticipantAttention]
    attention_note: str
