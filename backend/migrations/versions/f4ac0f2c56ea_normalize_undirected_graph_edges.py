"""normalize undirected graph edge storage

Revision ID: f4ac0f2c56ea
Revises: e63aa87205af
"""
from alembic import op


revision = "f4ac0f2c56ea"
down_revision = "e63aa87205af"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        DELETE FROM graph_edges
        WHERE source_id > target_id
          AND EXISTS (
              SELECT 1
              FROM graph_edges AS canonical
              WHERE canonical.source_id = graph_edges.target_id
                AND canonical.target_id = graph_edges.source_id
                AND canonical.relation = graph_edges.relation
                AND COALESCE(canonical.document_id, '') = COALESCE(graph_edges.document_id, '')
          )
    """)
    op.execute("""
        UPDATE graph_edges
        SET source_id = target_id, target_id = source_id
        WHERE source_id > target_id
    """)


def downgrade() -> None:
    pass
