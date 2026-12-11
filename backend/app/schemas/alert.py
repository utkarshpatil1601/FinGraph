from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AlertCreate(BaseModel):
    transaction_id: int = Field(gt=0)
    title: str = Field(min_length=1, max_length=200)
    severity: str
    description: str | None = None

    @model_validator(mode="after")
    def validate_severity(self):
        if self.severity not in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}:
            raise ValueError(
                "severity must be LOW, MEDIUM, HIGH, or CRITICAL"
            )
        return self


class AlertStatusUpdate(BaseModel):
    status: str

    @model_validator(mode="after")
    def validate_status(self):
        if self.status not in {"OPEN", "INVESTIGATING", "RESOLVED", "DISMISSED"}:
            raise ValueError(
                "status must be OPEN, INVESTIGATING, RESOLVED, or DISMISSED"
            )
        return self


class AlertResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    transaction_id: int
    title: str
    severity: str
    status: str
    description: str | None
    created_at: datetime
