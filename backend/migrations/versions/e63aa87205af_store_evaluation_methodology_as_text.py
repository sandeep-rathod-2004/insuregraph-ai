"""store evaluation methodology as text

Revision ID: e63aa87205af
Revises: e9db2599f322
Create Date: 2026-12-11 22:42:40.275439
"""
from alembic import op
import sqlalchemy as sa


revision = 'e63aa87205af'
down_revision = 'e9db2599f322'
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("evaluation_runs") as batch_op:
        batch_op.alter_column(
            "methodology",
            existing_type=sa.VARCHAR(length=100),
            type_=sa.Text(),
            existing_nullable=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("evaluation_runs") as batch_op:
        batch_op.alter_column(
            "methodology",
            existing_type=sa.Text(),
            type_=sa.VARCHAR(length=100),
            existing_nullable=False,
        )
