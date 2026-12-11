"""Persist graph membership for fast coverage filtering on the full ledger."""

from alembic import op
import sqlalchemy as sa


revision = "b58e401c7a2d"
down_revision = "a690f2d3c14b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "transactions",
        sa.Column(
            "gnn_scoreable",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_transactions_gnn_scoreable "
        "ON transactions (gnn_scoreable) WHERE gnn_scoreable"
    )


def downgrade() -> None:
    op.drop_index("ix_transactions_gnn_scoreable", table_name="transactions")
    op.drop_column("transactions", "gnn_scoreable")
