"""Expand persisted golden evaluation labels.

Revision ID: 8dc52a44c81f
Revises: 42ab319fed10
"""
from alembic import op
import sqlalchemy as sa


revision = "8dc52a44c81f"
down_revision = "42ab319fed10"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "golden_examples",
        sa.Column("expected_extracted_entities", sa.JSON(), server_default=sa.text("'[]'"), nullable=False),
    )
    op.add_column(
        "golden_examples",
        sa.Column("expected_relationships", sa.JSON(), server_default=sa.text("'[]'"), nullable=False),
    )
    op.add_column(
        "golden_examples",
        sa.Column("relevant_chunk_ids", sa.JSON(), server_default=sa.text("'[]'"), nullable=False),
    )
    op.add_column("golden_examples", sa.Column("extraction_text", sa.Text(), nullable=True))
    op.add_column(
        "golden_examples",
        sa.Column("evaluate_extraction", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    )
    op.add_column(
        "golden_examples",
        sa.Column("dataset_version", sa.String(length=120), server_default=sa.text("'unversioned'"), nullable=False),
    )
    op.add_column(
        "golden_examples",
        sa.Column("top_k", sa.Integer(), server_default=sa.text("5"), nullable=False),
    )
    op.add_column(
        "golden_examples",
        sa.Column("min_score", sa.Float(), server_default=sa.text("0.0"), nullable=False),
    )


def downgrade() -> None:
    op.drop_column("golden_examples", "min_score")
    op.drop_column("golden_examples", "top_k")
    op.drop_column("golden_examples", "dataset_version")
    op.drop_column("golden_examples", "evaluate_extraction")
    op.drop_column("golden_examples", "extraction_text")
    op.drop_column("golden_examples", "relevant_chunk_ids")
    op.drop_column("golden_examples", "expected_relationships")
    op.drop_column("golden_examples", "expected_extracted_entities")
