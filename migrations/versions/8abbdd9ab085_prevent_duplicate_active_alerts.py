
"""Prevent duplicate active alerts."""

from alembic import op
from sqlalchemy import text

revision = "8abbdd9ab085"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "uq_alerts_one_active_per_transaction",
        "alerts",
        ["transaction_id"],
        unique=True,
        postgresql_where=text(
            "status IN ('OPEN', 'INVESTIGATING')"
        ),
    )


def downgrade() -> None:
    op.drop_index(
        "uq_alerts_one_active_per_transaction",
        table_name="alerts",
    )
