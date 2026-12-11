from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


def utc_now():
    return datetime.now(timezone.utc)


class Transaction(Base):
    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    transaction_ref: Mapped[str] = mapped_column(
        String(100), unique=True, index=True
    )
    transaction_type: Mapped[str] = mapped_column(String(30), index=True)
    amount: Mapped[float] = mapped_column(Float)
    sender_account: Mapped[str | None] = mapped_column(
        String(100), nullable=True, index=True
    )
    receiver_account: Mapped[str | None] = mapped_column(
        String(100), nullable=True, index=True
    )
    transaction_step: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    is_fraud: Mapped[bool | None] = mapped_column(
        Boolean, nullable=True, index=True
    )
    gnn_scoreable: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

    risk_assessments: Mapped[list["RiskAssessment"]] = relationship(
        back_populates="transaction",
        cascade="all, delete-orphan",
        order_by=lambda: (
            RiskAssessment.assessed_at.desc(),
            RiskAssessment.id.desc(),
        ),
    )
    alerts: Mapped[list["Alert"]] = relationship(back_populates="transaction")


class RiskAssessment(Base):
    __tablename__ = "risk_assessments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    transaction_id: Mapped[int] = mapped_column(
        ForeignKey("transactions.id", ondelete="CASCADE"), index=True
    )
    model_name: Mapped[str] = mapped_column(String(100))
    model_version: Mapped[str] = mapped_column(String(50), default="v1")
    risk_score: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[str] = mapped_column(String(20), index=True)
    threshold: Mapped[float] = mapped_column(Float)
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    assessed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

    transaction: Mapped["Transaction"] = relationship(
        back_populates="risk_assessments"
    )


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    transaction_id: Mapped[int] = mapped_column(
        ForeignKey("transactions.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(200))
    severity: Mapped[str] = mapped_column(String(20), index=True)
    status: Mapped[str] = mapped_column(String(30), default="OPEN", index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

    transaction: Mapped["Transaction"] = relationship(back_populates="alerts")


class InvestigationCase(Base):
    __tablename__ = "investigation_cases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    case_ref: Mapped[str] = mapped_column(String(100), unique=True, index=True)
    title: Mapped[str] = mapped_column(String(200))
    priority: Mapped[str] = mapped_column(String(20), default="MEDIUM", index=True)
    status: Mapped[str] = mapped_column(String(30), default="OPEN", index=True)
    assigned_to: Mapped[str | None] = mapped_column(String(100), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    transaction_id: Mapped[int | None] = mapped_column(
        ForeignKey("transactions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    alert_id: Mapped[int | None] = mapped_column(
        ForeignKey("alerts.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    account_ref: Mapped[str | None] = mapped_column(
        String(100), nullable=True, index=True
    )
    decision: Mapped[str] = mapped_column(
        String(30), default="PENDING", index=True
    )
    decision_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    decided_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    transaction: Mapped["Transaction | None"] = relationship()
    alert: Mapped["Alert | None"] = relationship()


Index(
    "ix_risk_score_assessed_at",
    RiskAssessment.risk_score,
    RiskAssessment.assessed_at,
)
Index("ix_alert_status_created_at", Alert.status, Alert.created_at)
Index(
    "uq_alerts_one_active_per_transaction",
    Alert.transaction_id,
    unique=True,
    postgresql_where=text("status IN ('OPEN', 'INVESTIGATING')"),
    sqlite_where=text("status IN ('OPEN', 'INVESTIGATING')"),
)
Index(
    "ix_transactions_gnn_scoreable",
    Transaction.gnn_scoreable,
    postgresql_where=text("gnn_scoreable"),
    sqlite_where=text("gnn_scoreable = 1"),
)
