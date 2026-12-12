"""add document deletion outbox and workflow error details

Revision ID: 73b5c8e1d402
Revises: 71c4e8d2a901
"""
from alembic import op
import sqlalchemy as sa


revision = "73b5c8e1d402"
down_revision = "71c4e8d2a901"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "document_deletions",
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("owner_id", sa.String(length=36), nullable=True),
        sa.Column("source_path", sa.String(length=2048), nullable=True),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("max_attempts", sa.Integer(), nullable=False),
        sa.Column("lease_owner", sa.String(length=80), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("document_id"),
    )
    op.create_index(
        "ix_document_deletions_owner_id",
        "document_deletions",
        ["owner_id"],
        unique=False,
    )
    op.create_index(
        "ix_document_deletions_status_retry",
        "document_deletions",
        ["status", "next_attempt_at"],
        unique=False,
    )
    op.create_index(
        "ix_document_deletions_status_lease",
        "document_deletions",
        ["status", "lease_expires_at"],
        unique=False,
    )
    op.add_column("workflow_runs", sa.Column("error_code", sa.String(length=80), nullable=True))
    op.add_column("workflow_runs", sa.Column("error_type", sa.String(length=80), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("workflow_runs") as batch_op:
        batch_op.drop_column("error_type")
        batch_op.drop_column("error_code")
    op.drop_index("ix_document_deletions_status_lease", table_name="document_deletions")
    op.drop_index("ix_document_deletions_status_retry", table_name="document_deletions")
    op.drop_index("ix_document_deletions_owner_id", table_name="document_deletions")
    op.drop_table("document_deletions")
