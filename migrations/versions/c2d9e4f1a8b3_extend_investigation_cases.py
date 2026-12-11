"""Extend investigation_cases for Phase 6 case management."""

from alembic import op
import sqlalchemy as sa


revision = "c2d9e4f1a8b3"
down_revision = "8abbdd9ab085"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "investigation_cases",
        sa.Column("transaction_id", sa.Integer(), nullable=True),
    )
    op.add_column(
        "investigation_cases",
        sa.Column("alert_id", sa.Integer(), nullable=True),
    )
    op.add_column(
        "investigation_cases",
        sa.Column("account_ref", sa.String(length=100), nullable=True),
    )
    op.add_column(
        "investigation_cases",
        sa.Column(
            "decision",
            sa.String(length=30),
            nullable=False,
            server_default="PENDING",
        ),
    )
    op.add_column(
        "investigation_cases",
        sa.Column("decision_reason", sa.Text(), nullable=True),
    )
    op.add_column(
        "investigation_cases",
        sa.Column("evidence_summary", sa.Text(), nullable=True),
    )
    op.add_column(
        "investigation_cases",
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_investigation_cases_transaction_id",
        "investigation_cases",
        ["transaction_id"],
    )
    op.create_index(
        "ix_investigation_cases_alert_id",
        "investigation_cases",
        ["alert_id"],
    )
    op.create_index(
        "ix_investigation_cases_account_ref",
        "investigation_cases",
        ["account_ref"],
    )
    op.create_index(
        "ix_investigation_cases_decision",
        "investigation_cases",
        ["decision"],
    )
    op.create_foreign_key(
        "fk_cases_transaction_id",
        "investigation_cases",
        "transactions",
        ["transaction_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_foreign_key(
        "fk_cases_alert_id",
        "investigation_cases",
        "alerts",
        ["alert_id"],
        ["id"],
        ondelete="SET NULL",
    )


def downgrade() -> None:
    op.drop_constraint(
        "fk_cases_alert_id", "investigation_cases", type_="foreignkey"
    )
    op.drop_constraint(
        "fk_cases_transaction_id", "investigation_cases", type_="foreignkey"
    )
    op.drop_index(
        "ix_investigation_cases_decision", table_name="investigation_cases"
    )
    op.drop_index(
        "ix_investigation_cases_account_ref", table_name="investigation_cases"
    )
    op.drop_index(
        "ix_investigation_cases_alert_id", table_name="investigation_cases"
    )
    op.drop_index(
        "ix_investigation_cases_transaction_id", table_name="investigation_cases"
    )
    op.drop_column("investigation_cases", "decided_at")
    op.drop_column("investigation_cases", "evidence_summary")
    op.drop_column("investigation_cases", "decision_reason")
    op.drop_column("investigation_cases", "decision")
    op.drop_column("investigation_cases", "account_ref")
    op.drop_column("investigation_cases", "alert_id")
    op.drop_column("investigation_cases", "transaction_id")
