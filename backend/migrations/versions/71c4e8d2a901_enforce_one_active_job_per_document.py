"""enforce one active processing job per document

Revision ID: 71c4e8d2a901
Revises: 8dc52a44c81f
"""
from datetime import datetime, timezone

from alembic import op
import sqlalchemy as sa


revision = "71c4e8d2a901"
down_revision = "8dc52a44c81f"
branch_labels = None
depends_on = None

ACTIVE_STATUSES = ("PENDING", "QUEUED", "PROCESSING")
ACTIVE_STATUS_SQL = "status IN ('PENDING', 'QUEUED', 'PROCESSING')"


def upgrade() -> None:
    bind = op.get_bind()
    jobs = sa.table(
        "processing_jobs",
        sa.column("id", sa.String()),
        sa.column("document_id", sa.String()),
        sa.column("status", sa.String()),
        sa.column("lease_owner", sa.String()),
        sa.column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.column("heartbeat_at", sa.DateTime(timezone=True)),
        sa.column("dispatching_until", sa.DateTime(timezone=True)),
        sa.column("next_attempt_at", sa.DateTime(timezone=True)),
        sa.column("dispatched_at", sa.DateTime(timezone=True)),
        sa.column("last_error", sa.JSON()),
        sa.column("created_at", sa.DateTime(timezone=True)),
        sa.column("updated_at", sa.DateTime(timezone=True)),
    )
    documents = sa.table(
        "documents",
        sa.column("id", sa.String()),
        sa.column("task_id", sa.String()),
        sa.column("status", sa.String()),
    )
    rows = bind.execute(
        sa.select(
            jobs.c.id,
            jobs.c.document_id,
            jobs.c.status,
            jobs.c.lease_owner,
            jobs.c.lease_expires_at,
            jobs.c.heartbeat_at,
            jobs.c.dispatching_until,
            jobs.c.next_attempt_at,
            jobs.c.dispatched_at,
            jobs.c.last_error,
            jobs.c.created_at,
            jobs.c.updated_at,
            documents.c.task_id.label("document_task_id"),
            documents.c.status.label("document_status"),
        )
        .select_from(jobs.join(documents, jobs.c.document_id == documents.c.id))
        .where(jobs.c.status.in_(ACTIVE_STATUSES))
        .order_by(jobs.c.document_id, jobs.c.updated_at.desc(), jobs.c.created_at.desc(), jobs.c.id)
    ).mappings().all()

    grouped = {}
    for row in rows:
        grouped.setdefault(row["document_id"], []).append(row)

    now = datetime.now(timezone.utc)
    for active_jobs in grouped.values():
        if len(active_jobs) < 2:
            continue
        for job in active_jobs:
            lease_expires_at = job["lease_expires_at"]
            if lease_expires_at is not None and lease_expires_at.tzinfo is None:
                lease_expires_at = lease_expires_at.replace(tzinfo=timezone.utc)
            if (
                job["status"] == "PROCESSING"
                and lease_expires_at is not None
                and lease_expires_at > now
            ):
                raise RuntimeError(
                    "Cannot reconcile duplicate active jobs while a processing lease is unexpired."
                )

    for document_id, active_jobs in grouped.items():
        if active_jobs[0]["document_status"] == "COMPLETED":
            for job in active_jobs:
                bind.execute(
                    jobs.update()
                    .where(jobs.c.id == job["id"])
                    .values(
                        status="COMPLETED",
                        lease_owner=None,
                        lease_expires_at=None,
                        heartbeat_at=None,
                        dispatching_until=None,
                        next_attempt_at=None,
                        dispatched_at=None,
                        updated_at=now,
                    )
                )
            continue

        current_job = next(
            (job for job in active_jobs if job["id"] == job["document_task_id"]),
            active_jobs[0],
        )
        for job in active_jobs:
            if job["id"] == current_job["id"]:
                continue
            previous_error = job["last_error"]
            error = {
                "error_code": "DUPLICATE_ACTIVE_JOB_SUPERSEDED",
                "error_type": "MigrationReconciliation",
                "error_message": "Another active job for this document was retained during migration.",
            }
            if previous_error is not None:
                error["previous_error"] = previous_error
            bind.execute(
                jobs.update()
                .where(jobs.c.id == job["id"])
                .values(
                    status="FAILED",
                    lease_owner=None,
                    lease_expires_at=None,
                    heartbeat_at=None,
                    dispatching_until=None,
                    next_attempt_at=None,
                    dispatched_at=None,
                    last_error=error,
                    updated_at=now,
                )
            )
        bind.execute(
            documents.update()
            .where(documents.c.id == document_id)
            .values(task_id=current_job["id"], status=current_job["status"])
        )

    op.create_index(
        "uq_processing_jobs_one_active_per_document",
        "processing_jobs",
        ["document_id"],
        unique=True,
        postgresql_where=sa.text(ACTIVE_STATUS_SQL),
        sqlite_where=sa.text(ACTIVE_STATUS_SQL),
    )


def downgrade() -> None:
    op.drop_index(
        "uq_processing_jobs_one_active_per_document",
        table_name="processing_jobs",
    )
