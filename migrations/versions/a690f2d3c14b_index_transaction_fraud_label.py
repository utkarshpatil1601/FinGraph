"""Index PaySim fraud labels for full-ledger dashboard and filters."""

from alembic import op


revision = "a690f2d3c14b"
down_revision = "d41a7c3e92bf"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_transactions_is_fraud "
        "ON transactions (is_fraud)"
    )


def downgrade() -> None:
    op.drop_index("ix_transactions_is_fraud", table_name="transactions")
