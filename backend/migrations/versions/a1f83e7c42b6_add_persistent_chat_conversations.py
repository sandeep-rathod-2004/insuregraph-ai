"""add persistent chat conversations

Revision ID: a1f83e7c42b6
Revises: 74d2f6a91c30
"""
from uuid import uuid4

import sqlalchemy as sa
from alembic import op


revision = "a1f83e7c42b6"
down_revision = "74d2f6a91c30"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "chat_conversations",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("owner_id", sa.String(length=36), nullable=True),
        sa.Column("title", sa.String(length=120), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_chat_conversations_owner_id"),
        "chat_conversations",
        ["owner_id"],
        unique=False,
    )
    with op.batch_alter_table("chat_messages") as batch_op:
        batch_op.add_column(sa.Column("conversation_id", sa.String(length=36), nullable=True))
        batch_op.create_foreign_key(
            "fk_chat_messages_conversation_id_chat_conversations",
            "chat_conversations",
            ["conversation_id"],
            ["id"],
            ondelete="CASCADE",
        )
    op.create_index(
        op.f("ix_chat_messages_conversation_id"),
        "chat_messages",
        ["conversation_id"],
        unique=False,
    )

    bind = op.get_bind()
    messages = sa.table(
        "chat_messages",
        sa.column("id", sa.String(length=36)),
        sa.column("owner_id", sa.String(length=36)),
        sa.column("conversation_id", sa.String(length=36)),
        sa.column("question", sa.Text()),
        sa.column("created_at", sa.DateTime(timezone=True)),
    )
    conversations = sa.table(
        "chat_conversations",
        sa.column("id", sa.String(length=36)),
        sa.column("owner_id", sa.String(length=36)),
        sa.column("title", sa.String(length=120)),
        sa.column("created_at", sa.DateTime(timezone=True)),
        sa.column("updated_at", sa.DateTime(timezone=True)),
    )
    legacy_groups = bind.execute(
        sa.select(
            messages.c.owner_id,
            sa.func.min(messages.c.created_at),
            sa.func.max(messages.c.created_at),
        )
        .where(messages.c.conversation_id.is_(None))
        .group_by(messages.c.owner_id)
    ).all()
    for owner_id, created_at, updated_at in legacy_groups:
        owner_filter = (
            messages.c.owner_id.is_(None)
            if owner_id is None
            else messages.c.owner_id == owner_id
        )
        first_question = bind.execute(
            sa.select(messages.c.question)
            .where(owner_filter)
            .order_by(messages.c.created_at, messages.c.id)
            .limit(1)
        ).scalar_one()
        title = " ".join(first_question.split())[:120] or "Previous chat history"
        conversation_id = str(uuid4())
        bind.execute(
            sa.insert(conversations).values(
                id=conversation_id,
                owner_id=owner_id,
                title=title,
                created_at=created_at,
                updated_at=updated_at,
            )
        )
        bind.execute(
            sa.update(messages)
            .where(owner_filter, messages.c.conversation_id.is_(None))
            .values(conversation_id=conversation_id)
        )


def downgrade() -> None:
    op.drop_index(op.f("ix_chat_messages_conversation_id"), table_name="chat_messages")
    with op.batch_alter_table("chat_messages") as batch_op:
        batch_op.drop_constraint(
            "fk_chat_messages_conversation_id_chat_conversations",
            type_="foreignkey",
        )
        batch_op.drop_column("conversation_id")
    op.drop_index(op.f("ix_chat_conversations_owner_id"), table_name="chat_conversations")
    op.drop_table("chat_conversations")
