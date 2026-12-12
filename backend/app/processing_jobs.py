import logging
import os
from hashlib import sha256
from datetime import timedelta
from threading import Event, Thread
from uuid import uuid4

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from . import database
from .db_models import Document, ProcessingJob, utc_now
from .document_service import process_document
from .storage import read_source

logger = logging.getLogger("insuregraph.processing_jobs")

PROCESSING_LEASE_SECONDS = int(os.getenv("PROCESSING_LEASE_SECONDS", "60"))
PROCESSING_HEARTBEAT_SECONDS = max(1, PROCESSING_LEASE_SECONDS // 3)
PROCESSING_RECOVERY_INTERVAL_SECONDS = int(os.getenv("PROCESSING_RECOVERY_INTERVAL_SECONDS", "5"))
OUTBOX_DISPATCH_LEASE_SECONDS = 30
ACTIVE_JOB_STATUSES = ("PENDING", "QUEUED", "PROCESSING")


class ProcessingJobConflict(Exception):
    pass

if not 15 <= PROCESSING_LEASE_SECONDS <= 3600:
    raise ValueError("PROCESSING_LEASE_SECONDS must be between 15 and 3600.")
if PROCESSING_RECOVERY_INTERVAL_SECONDS < 1:
    raise ValueError("PROCESSING_RECOVERY_INTERVAL_SECONDS must be at least 1.")


def create_processing_job(db: Session, document: Document, max_attempts: int = 3) -> ProcessingJob:
    active_job = db.scalar(
        select(ProcessingJob.id)
        .where(
            ProcessingJob.document_id == document.id,
            ProcessingJob.status.in_(ACTIVE_JOB_STATUSES),
        )
        .limit(1)
    )
    if active_job is not None:
        raise ProcessingJobConflict("An active processing job already exists for this document.")
    job = ProcessingJob(
        id=str(uuid4()),
        document_id=document.id,
        status="PENDING",
        max_attempts=max_attempts,
    )
    document.status = "PENDING"
    document.task_id = job.id
    db.add(job)
    return job


def create_retry_processing_job(
    db: Session,
    document: Document,
    max_attempts: int = 3,
) -> ProcessingJob:
    expected_task_id = document.task_id
    expected_task = (
        Document.task_id.is_(None)
        if expected_task_id is None
        else Document.task_id == expected_task_id
    )
    changed = db.execute(
        update(Document)
        .where(
            Document.id == document.id,
            Document.status == document.status,
            expected_task,
        )
        .values(status="PENDING", progress=0, error=None, task_id=None)
        .execution_options(synchronize_session=False)
    ).rowcount
    if changed != 1:
        raise ProcessingJobConflict("The document changed while its retry was being submitted.")
    db.refresh(document)
    return create_processing_job(db, document, max_attempts=max_attempts)


def _safe_error(exc: Exception, code: str) -> dict:
    return {
        "error_code": code,
        "error_type": type(exc).__name__,
        "error_message": "Processing could not be completed. Check service logs for details.",
    }


def dispatch_job(job_id: str) -> bool:
    now = utc_now()
    dispatch_deadline = now + timedelta(seconds=OUTBOX_DISPATCH_LEASE_SECONDS)
    with database.SessionLocal() as db:
        result = db.execute(
            update(ProcessingJob)
            .where(
                ProcessingJob.id == job_id,
                or_(
                    ProcessingJob.status == "PENDING",
                    and_(
                        ProcessingJob.status == "QUEUED",
                        or_(ProcessingJob.next_attempt_at.is_(None), ProcessingJob.next_attempt_at <= now),
                        or_(
                            ProcessingJob.dispatched_at.is_(None),
                            ProcessingJob.dispatched_at <= now - timedelta(seconds=PROCESSING_LEASE_SECONDS),
                        ),
                    ),
                ),
                or_(ProcessingJob.dispatching_until.is_(None), ProcessingJob.dispatching_until <= now),
            ).execution_options(synchronize_session=False)
            .values(
                status="QUEUED",
                dispatching_until=dispatch_deadline,
                updated_at=now,
            )
        )
        db.commit()
        if result.rowcount != 1:
            return False

    try:
        from .celery_app import celery_app
        from .tasks import process_document_task

        with celery_app.connection_for_write() as connection:
            connection.ensure_connection(max_retries=0)
            process_document_task.apply_async(
                args=[job_id],
                task_id=job_id,
                producer=connection.Producer(),
                retry=False,
            )
    except Exception as exc:
        error = _safe_error(exc, "QUEUE_PUBLISH_FAILED")
        with database.SessionLocal() as db:
            db.execute(
                update(ProcessingJob)
                .where(ProcessingJob.id == job_id, ProcessingJob.status == "QUEUED")
                .values(
                    dispatching_until=None,
                    next_attempt_at=utc_now() + timedelta(seconds=5),
                    dispatched_at=None,
                    last_error=error,
                    updated_at=utc_now(),
                ).execution_options(synchronize_session=False)
            )
            db.commit()
        logger.warning("Processing job %s remains in the outbox after publish failure (%s).", job_id, type(exc).__name__)
        return False

    with database.SessionLocal() as db:
        db.execute(
            update(ProcessingJob)
            .where(ProcessingJob.id == job_id, ProcessingJob.status == "QUEUED")
            .values(
                dispatching_until=None,
                dispatched_at=utc_now(),
                next_attempt_at=None,
                updated_at=utc_now(),
            ).execution_options(synchronize_session=False)
        )
        db.commit()
    return True


def recover_processing_jobs() -> dict[str, int]:
    now = utc_now()
    due_ids: list[str] = []
    recovered = failed = 0

    with database.SessionLocal() as db:
        stale_jobs = db.query(ProcessingJob).filter(
            ProcessingJob.status == "PROCESSING",
            ProcessingJob.lease_expires_at.is_not(None),
            ProcessingJob.lease_expires_at <= now,
        ).limit(100).all()
        for job in stale_jobs:
            error = {
                "error_code": "PROCESSING_LEASE_EXPIRED",
                "error_type": "WorkerLost",
                "error_message": "The processing worker stopped renewing its lease before the task completed.",
            }
            if job.attempts >= job.max_attempts:
                changed = db.execute(
                    update(ProcessingJob)
                    .where(
                        ProcessingJob.id == job.id,
                        ProcessingJob.status == "PROCESSING",
                        ProcessingJob.lease_expires_at <= now,
                    )
                    .values(
                        status="FAILED",
                        lease_owner=None,
                        lease_expires_at=None,
                        last_error=error,
                        updated_at=now,
                    ).execution_options(synchronize_session=False)
                ).rowcount
                if changed:
                    document = db.get(Document, job.document_id)
                    if document is not None:
                        document.status = "FAILED"
                        document.error = error
                        document.progress = 100
                    failed += 1
                continue

            changed = db.execute(
                update(ProcessingJob)
                .where(
                    ProcessingJob.id == job.id,
                    ProcessingJob.status == "PROCESSING",
                    ProcessingJob.lease_expires_at <= now,
                )
                .values(
                    status="QUEUED",
                    lease_owner=None,
                    lease_expires_at=None,
                    heartbeat_at=None,
                    next_attempt_at=now,
                    dispatching_until=None,
                    last_error=error,
                    updated_at=now,
                ).execution_options(synchronize_session=False)
            ).rowcount
            if changed:
                document = db.get(Document, job.document_id)
                if document is not None:
                    document.status = "QUEUED"
                recovered += 1

        due_ids = list(db.query(ProcessingJob.id).filter(
            or_(
                ProcessingJob.status == "PENDING",
                and_(
                    ProcessingJob.status == "QUEUED",
                    or_(ProcessingJob.next_attempt_at.is_(None), ProcessingJob.next_attempt_at <= now),
                    or_(
                        ProcessingJob.dispatched_at.is_(None),
                        ProcessingJob.dispatched_at <= now - timedelta(seconds=PROCESSING_LEASE_SECONDS),
                    ),
                ),
            )
        ).limit(100).all())
        db.commit()

    for (job_id,) in due_ids:
        dispatch_job(job_id)
    return {"recovered": recovered, "failed": failed, "dispatched": len(due_ids)}


def _claim_job(job_id: str, lease_owner: str) -> tuple[bool, str]:
    now = utc_now()
    with database.SessionLocal() as db:
        job = db.get(ProcessingJob, job_id)
        if job is None:
            return False, "MISSING"
        document = db.get(Document, job.document_id)
        if document is None:
            return False, "MISSING"
        if job.status == "COMPLETED":
            db.rollback()
            return False, "COMPLETED"
        if document.status == "COMPLETED" and job.status in ACTIVE_JOB_STATUSES:
            db.execute(
                update(ProcessingJob)
                .where(ProcessingJob.id == job_id, ProcessingJob.status.in_(ACTIVE_JOB_STATUSES))
                .values(
                    status="COMPLETED",
                    lease_owner=None,
                    lease_expires_at=None,
                    heartbeat_at=None,
                    dispatching_until=None,
                    next_attempt_at=None,
                    updated_at=now,
                )
                .execution_options(synchronize_session=False)
            )
            db.commit()
            return False, "COMPLETED"
        if document.status == "COMPLETED":
            db.rollback()
            return False, job.status
        if document.task_id is not None and document.task_id != job_id:
            db.execute(
                update(ProcessingJob)
                .where(ProcessingJob.id == job_id, ProcessingJob.status.in_(ACTIVE_JOB_STATUSES))
                .values(
                    status="FAILED",
                    lease_owner=None,
                    lease_expires_at=None,
                    heartbeat_at=None,
                    dispatching_until=None,
                    next_attempt_at=None,
                    last_error=_safe_error(
                        ProcessingJobConflict("The job was superseded by a newer document retry."),
                        "JOB_SUPERSEDED",
                    ),
                    updated_at=now,
                )
                .execution_options(synchronize_session=False)
            )
            db.commit()
            return False, "FAILED"
        changed = db.execute(
            update(ProcessingJob)
            .where(
                ProcessingJob.id == job_id,
                ProcessingJob.attempts < ProcessingJob.max_attempts,
                or_(
                    ProcessingJob.status == "PENDING",
                    and_(
                        ProcessingJob.status == "QUEUED",
                        or_(ProcessingJob.next_attempt_at.is_(None), ProcessingJob.next_attempt_at <= now),
                    ),
                    and_(
                        ProcessingJob.status == "PROCESSING",
                        ProcessingJob.lease_expires_at <= now,
                    ),
                ),
            )
            .values(
                status="PROCESSING",
                attempts=ProcessingJob.attempts + 1,
                lease_owner=lease_owner,
                lease_expires_at=now + timedelta(seconds=PROCESSING_LEASE_SECONDS),
                heartbeat_at=now,
                next_attempt_at=None,
                dispatching_until=None,
                updated_at=now,
            ).execution_options(synchronize_session=False)
        ).rowcount
        if changed:
            job = db.get(ProcessingJob, job_id)
            if job is not None:
                document = db.get(Document, job.document_id)
                if document is not None:
                    document.status = "PROCESSING"
                    document.error = None
            db.commit()
            return True, "PROCESSING"
        db.rollback()
        job = db.get(ProcessingJob, job_id)
        return False, job.status if job is not None else "MISSING"


def _heartbeat(job_id: str, lease_owner: str, stopped: Event) -> None:
    while not stopped.wait(PROCESSING_HEARTBEAT_SECONDS):
        now = utc_now()
        try:
            with database.SessionLocal() as db:
                changed = db.execute(
                    update(ProcessingJob)
                    .where(
                        ProcessingJob.id == job_id,
                        ProcessingJob.status == "PROCESSING",
                        ProcessingJob.lease_owner == lease_owner,
                    )
                    .values(
                        heartbeat_at=now,
                        lease_expires_at=now + timedelta(seconds=PROCESSING_LEASE_SECONDS),
                        updated_at=now,
                    ).execution_options(synchronize_session=False)
                ).rowcount
                db.commit()
                if not changed:
                    logger.error("Processing lease for job %s was lost.", job_id)
                    return
        except OperationalError:
            logger.exception("Could not renew processing lease for job %s.", job_id)


def execute_processing_job(job_id: str, password: str | None = None) -> dict:
    if database.engine.dialect.name != "postgresql":
        return _execute_with_lease(job_id, password)

    with database.SessionLocal() as db:
        document_id = db.scalar(
            select(ProcessingJob.document_id).where(ProcessingJob.id == job_id)
        )
    if document_id is None:
        return _execute_with_lease(job_id, password)

    lock_key = _document_advisory_lock_key(document_id)
    with database.engine.connect() as lock_connection:
        acquired = bool(lock_connection.scalar(select(func.pg_try_advisory_lock(lock_key))))
        if not acquired:
            return {"job_id": job_id, "status": "PROCESSING"}
        try:
            return _execute_with_lease(job_id, password)
        finally:
            try:
                lock_connection.scalar(select(func.pg_advisory_unlock(lock_key)))
                lock_connection.commit()
            except Exception:
                lock_connection.invalidate()
                raise


def _document_advisory_lock_key(document_id: str) -> int:
    return int.from_bytes(
        sha256(f"document:{document_id}".encode("utf-8")).digest()[:8],
        "big",
        signed=True,
    )


def _execute_with_lease(job_id: str, password: str | None) -> dict:
    lease_owner = str(uuid4())
    claimed, status = _claim_job(job_id, lease_owner)
    if not claimed:
        return {"job_id": job_id, "status": status}

    stopped = Event()
    heartbeat = Thread(target=_heartbeat, args=(job_id, lease_owner, stopped), daemon=True)
    heartbeat.start()
    try:
        with database.SessionLocal() as db:
            job = db.get(ProcessingJob, job_id)
            document = db.get(Document, job.document_id) if job is not None else None
            if document is None or not document.source_path:
                raise FileNotFoundError("The retained source file is unavailable.")
            payload = read_source(document.source_path)
            processed = process_document(db, document.id, payload, password)

            completed = db.execute(
                update(ProcessingJob)
                .where(
                    ProcessingJob.id == job_id,
                    ProcessingJob.status == "PROCESSING",
                    ProcessingJob.lease_owner == lease_owner,
                )
                .values(
                    status="COMPLETED",
                    lease_owner=None,
                    lease_expires_at=None,
                    heartbeat_at=None,
                    updated_at=utc_now(),
                )
            ).rowcount
            if completed != 1:
                raise RuntimeError("Processing lease was lost before job completion.")
            db.commit()
            return {"job_id": job_id, "document_id": processed.id, "status": "COMPLETED"}
    except Exception as exc:
        _record_failure(job_id, lease_owner, exc)
        logger.warning("Processing job %s failed (%s).", job_id, type(exc).__name__)
        with database.SessionLocal() as db:
            job = db.get(ProcessingJob, job_id)
            return {"job_id": job_id, "status": job.status if job is not None else "FAILED"}
    finally:
        stopped.set()
        heartbeat.join(timeout=1)


def _record_failure(job_id: str, lease_owner: str, exc: Exception) -> None:
    now = utc_now()
    with database.SessionLocal() as db:
        job = db.get(ProcessingJob, job_id)
        if job is None or job.status != "PROCESSING" or job.lease_owner != lease_owner:
            logger.error("Failure for processing job %s could not be recorded because its lease changed.", job_id)
            return
        document = db.get(Document, job.document_id)
        error = (
            document.error
            if document is not None and isinstance(document.error, dict)
            else _safe_error(exc, "PROCESSING_FAILED")
        )
        retryable = isinstance(exc, (OperationalError, ConnectionError, TimeoutError))
        terminal = job.attempts >= job.max_attempts or not retryable
        delay = min(5 * (2 ** max(job.attempts - 1, 0)), 60)
        job.status = "FAILED" if terminal else "QUEUED"
        job.lease_owner = None
        job.lease_expires_at = None
        job.heartbeat_at = None
        job.dispatched_at = None
        job.next_attempt_at = None if terminal else now + timedelta(seconds=delay)
        job.last_error = error
        job.updated_at = now

        if document is not None:
            document.status = "FAILED" if terminal else "QUEUED"
            document.error = error
            document.progress = 100 if terminal else document.progress
        db.commit()
