"""add user preferences

Revision ID: d2a6f8b4c9e1
Revises: c8f7a2b1d4e6
"""
from alembic import op
import sqlalchemy as sa


revision = "d2a6f8b4c9e1"
down_revision = "c8f7a2b1d4e6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("users") as batch_op:
        batch_op.add_column(
            sa.Column(
                "preferences",
                sa.JSON(),
                server_default=sa.text("'{}'"),
                nullable=False,
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("users") as batch_op:
        batch_op.drop_column("preferences")
