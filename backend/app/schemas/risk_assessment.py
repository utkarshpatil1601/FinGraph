from pydantic import BaseModel, Field, model_validator


class RiskAssessmentCreate(BaseModel):
    model_name: str = Field(min_length=1, max_length=100)
    model_version: str = Field(default="v1", max_length=50)
    risk_score: float = Field(ge=0.0, le=1.0)
    risk_level: str
    threshold: float = Field(ge=0.0, le=1.0)
    explanation: str | None = None

    @model_validator(mode="after")
    def validate_risk_level(self):
        if self.risk_level not in {"LOW", "MEDIUM", "HIGH"}:
            raise ValueError("risk_level must be LOW, MEDIUM, or HIGH")
        return self
