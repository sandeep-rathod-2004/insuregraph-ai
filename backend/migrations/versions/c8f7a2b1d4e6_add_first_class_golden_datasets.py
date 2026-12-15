"""add first-class golden datasets

Revision ID: c8f7a2b1d4e6
Revises: a1f83e7c42b6
"""
from uuid import NAMESPACE_URL, uuid5

import sqlalchemy as sa
from alembic import op


revision = "c8f7a2b1d4e6"
down_revision = "a1f83e7c42b6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "golden_datasets",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("owner_id", sa.String(length=36), nullable=True),
        sa.Column("scope_key", sa.String(length=36), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("legacy", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("scope_key", "name"),
    )
    op.create_index(
        op.f("ix_golden_datasets_owner"),
        "golden_datasets",
        ["owner_id"],
        unique=False,
    )

    op.create_table(
        "golden_dataset_versions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("dataset_id", sa.String(length=36), nullable=False),
        sa.Column("version", sa.String(length=120), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("corpus_mode", sa.String(length=24), nullable=False),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["dataset_id"], ["golden_datasets.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("dataset_id", "version"),
    )
    op.create_index(
        op.f("ix_golden_dataset_versions_dataset"),
        "golden_dataset_versions",
        ["dataset_id"],
        unique=False,
    )

    op.create_table(
        "golden_dataset_chunks",
        sa.Column("dataset_version_id", sa.String(length=36), nullable=False),
        sa.Column("chunk_id", sa.String(length=80), nullable=False),
        sa.Column("owner_id", sa.String(length=36), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["dataset_version_id"],
            ["golden_dataset_versions.id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(["chunk_id"], ["document_chunks.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("dataset_version_id", "chunk_id"),
    )
    op.create_index(
        op.f("ix_golden_dataset_chunks_version"),
        "golden_dataset_chunks",
        ["dataset_version_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_golden_dataset_chunks_owner"),
        "golden_dataset_chunks",
        ["owner_id"],
        unique=False,
    )

    with op.batch_alter_table("golden_examples") as batch_op:
        batch_op.add_column(
            sa.Column("dataset_version_id", sa.String(length=36), nullable=True),
        )
        batch_op.add_column(
            sa.Column("position", sa.Integer(), server_default=sa.text("0"), nullable=False),
        )
        batch_op.add_column(
            sa.Column(
                "updated_at",
                sa.DateTime(timezone=True),
                server_default=sa.text("CURRENT_TIMESTAMP"),
                nullable=False,
            ),
        )
        batch_op.create_index(
            op.f("ix_golden_examples_dataset_version_id"),
            ["dataset_version_id"],
            unique=False,
        )
        batch_op.create_foreign_key(
            "fk_golden_examples_dataset_version_id_golden_dataset_versions",
            "golden_dataset_versions",
            ["dataset_version_id"],
            ["id"],
            ondelete="CASCADE",
        )

    with op.batch_alter_table("evaluation_runs") as batch_op:
        batch_op.add_column(sa.Column("dataset_id", sa.String(length=120), nullable=True))
        batch_op.add_column(sa.Column("dataset_name", sa.String(length=120), nullable=True))
        batch_op.add_column(sa.Column("dataset_version", sa.String(length=120), nullable=True))
        batch_op.add_column(sa.Column("schema_version", sa.Integer(), nullable=True))
        batch_op.add_column(
            sa.Column("dataset_version_id", sa.String(length=36), nullable=True),
        )
        batch_op.create_index(
            op.f("ix_evaluation_runs_dataset_version_id"),
            ["dataset_version_id"],
            unique=False,
        )
        batch_op.create_foreign_key(
            "fk_evaluation_runs_dataset_version_id_golden_dataset_versions",
            "golden_dataset_versions",
            ["dataset_version_id"],
            ["id"],
            ondelete="SET NULL",
        )

    bind = op.get_bind()
    examples = sa.table(
        "golden_examples",
        sa.column("id", sa.String(length=36)),
        sa.column("owner_id", sa.String(length=36)),
        sa.column("dataset_version", sa.String(length=120)),
        sa.column("dataset_version_id", sa.String(length=36)),
        sa.column("created_at", sa.DateTime(timezone=True)),
    )
    datasets = sa.table(
        "golden_datasets",
        sa.column("id", sa.String(length=36)),
        sa.column("owner_id", sa.String(length=36)),
        sa.column("scope_key", sa.String(length=36)),
        sa.column("name", sa.String(length=120)),
        sa.column("legacy", sa.Boolean()),
        sa.column("created_at", sa.DateTime(timezone=True)),
        sa.column("updated_at", sa.DateTime(timezone=True)),
    )
    versions = sa.table(
        "golden_dataset_versions",
        sa.column("id", sa.String(length=36)),
        sa.column("dataset_id", sa.String(length=36)),
        sa.column("version", sa.String(length=120)),
        sa.column("schema_version", sa.Integer()),
        sa.column("status", sa.String(length=24)),
        sa.column("corpus_mode", sa.String(length=24)),
        sa.column("published_at", sa.DateTime(timezone=True)),
        sa.column("created_at", sa.DateTime(timezone=True)),
        sa.column("updated_at", sa.DateTime(timezone=True)),
    )

    legacy_groups = bind.execute(
        sa.select(
            examples.c.owner_id,
            examples.c.dataset_version,
            sa.func.min(examples.c.created_at),
        )
        .where(examples.c.dataset_version_id.is_(None))
        .group_by(examples.c.owner_id, examples.c.dataset_version)
    ).all()
    for owner_id, raw_version, created_at in legacy_groups:
        scope_key = owner_id or "public"
        dataset_id = str(uuid5(
            NAMESPACE_URL,
            f"legacy-golden-dataset:{scope_key}:{raw_version}",
        ))
        version_id = str(uuid5(
            NAMESPACE_URL,
            f"legacy-golden-version:{dataset_id}:{raw_version}",
        ))
        name = f"Legacy dataset {raw_version}"[:111] + "-" + dataset_id[:8]
        bind.execute(
            sa.insert(datasets).values(
                id=dataset_id,
                owner_id=owner_id,
                scope_key=scope_key,
                name=name,
                legacy=True,
                created_at=created_at,
                updated_at=created_at,
            )
        )
        bind.execute(
            sa.insert(versions).values(
                id=version_id,
                dataset_id=dataset_id,
                version=raw_version,
                schema_version=1,
                status="published",
                corpus_mode="owner",
                published_at=created_at,
                created_at=created_at,
                updated_at=created_at,
            )
        )
        owner_filter = (
            examples.c.owner_id.is_(None)
            if owner_id is None
            else examples.c.owner_id == owner_id
        )
        bind.execute(
            sa.update(examples)
            .where(
                owner_filter,
                examples.c.dataset_version == raw_version,
                examples.c.dataset_version_id.is_(None),
            )
            .values(dataset_version_id=version_id)
        )


def downgrade() -> None:
    with op.batch_alter_table("evaluation_runs") as batch_op:
        batch_op.drop_constraint(
            "fk_evaluation_runs_dataset_version_id_golden_dataset_versions",
            type_="foreignkey",
        )
        batch_op.drop_index(op.f("ix_evaluation_runs_dataset_version_id"))
        batch_op.drop_column("dataset_version_id")
        batch_op.drop_column("schema_version")
        batch_op.drop_column("dataset_version")
        batch_op.drop_column("dataset_name")
        batch_op.drop_column("dataset_id")

    with op.batch_alter_table("golden_examples") as batch_op:
        batch_op.drop_constraint(
            "fk_golden_examples_dataset_version_id_golden_dataset_versions",
            type_="foreignkey",
        )
        batch_op.drop_index(op.f("ix_golden_examples_dataset_version_id"))
        batch_op.drop_column("updated_at")
        batch_op.drop_column("position")
        batch_op.drop_column("dataset_version_id")

    op.drop_index(op.f("ix_golden_dataset_chunks_owner"), table_name="golden_dataset_chunks")
    op.drop_index(op.f("ix_golden_dataset_chunks_version"), table_name="golden_dataset_chunks")
    op.drop_table("golden_dataset_chunks")
    op.drop_index(op.f("ix_golden_dataset_versions_dataset"), table_name="golden_dataset_versions")
    op.drop_table("golden_dataset_versions")
    op.drop_index(op.f("ix_golden_datasets_owner"), table_name="golden_datasets")
    op.drop_table("golden_datasets")
