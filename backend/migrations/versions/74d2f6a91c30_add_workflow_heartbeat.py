"""add persisted workflow heartbeat

Revision ID: 74d2f6a91c30
Revises: 73b5c8e1d402
"""
from alembic import op
import sqlalchemy as sa


revision = "74d2f6a91c30"
down_revision = "73b5c8e1d402"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "workflow_runs",
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_workflow_runs_status_heartbeat",
        "workflow_runs",
        ["status", "heartbeat_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_workflow_runs_status_heartbeat", table_name="workflow_runs")
    op.drop_column("workflow_runs", "heartbeat_at")
