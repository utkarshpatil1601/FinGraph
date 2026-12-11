"""Ensure the active-alert uniqueness index exists in deployed databases."""

from alembic import op


revision = "d41a7c3e92bf"
down_revision = "c2d9e4f1a8b3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Some databases were stamped at the prior revision without this index.
    # IF NOT EXISTS also keeps fresh installs safe after the original migration.
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS "
        "uq_alerts_one_active_per_transaction ON alerts (transaction_id) "
        "WHERE status IN ('OPEN', 'INVESTIGATING')"
    )


def downgrade() -> None:
    op.drop_index(
        "uq_alerts_one_active_per_transaction",
        table_name="alerts",
    )
