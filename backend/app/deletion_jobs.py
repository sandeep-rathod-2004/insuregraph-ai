import logging
from datetime import timedelta
from threading import Event, Thread
from uuid import uuid4

from sqlalchemy import and_, or_, select, update

from . import database
from .db_models import Document, DocumentDeletion, ProcessingJob, utc_now
from .graph_store import remove_document_graph
from .retrieval import retriever
from .state import state
from .storage import remove_source

logger = logging.getLogger("insuregraph.deletion_jobs")

DELETION_LEASE_SECONDS = 60
DELETION_HEARTBEAT_SECONDS = max(1, DELETION_LEASE_SECONDS // 3)
DELETION_MAX_ATTEMPTS = 5
DELETION_BATCH_SIZE = 100
ACTIVE_PROCESSING_STATUSES = ("PENDING", "QUEUED")


class DocumentDeletionConflict(Exception):
    pass


def begin_document_deletion(db, document: Document) -> DocumentDeletion:
    active_processing = db.scalar(
        select(ProcessingJob.id)
        .where(
            ProcessingJob.document_id == document.id,
            ProcessingJob.status == "PROCESSING",
        )
        .limit(1)
    )
    if active_processing is not None:
        raise DocumentDeletionConflict("The document is currently being processed.")

    db.execute(
        update(ProcessingJob)
        .where(
            ProcessingJob.document_id == document.id,
            ProcessingJob.status.in_(ACTIVE_PROCESSING_STATUSES),
        )
        .values(
            status="FAILED",
            lease_owner=None,
            lease_expires_at=None,
            heartbeat_at=None,
            dispatching_until=None,
            next_attempt_at=None,
            dispatched_at=None,
            last_error={
                "error_code": "DOCUMENT_DELETED",
                "error_type": "DocumentDeletion",
                "error_message": "The queued processing job was canceled because its document was deleted.",
            },
        )
        .execution_options(synchronize_session=False)
    )
    if db.scalar(
        select(ProcessingJob.id)
        .where(
            ProcessingJob.document_id == document.id,
            ProcessingJob.status == "PROCESSING",
        )
        .limit(1)
    ) is not None:
        raise DocumentDeletionConflict("The document is currently being processed.")

    if db.get(DocumentDeletion, document.id) is not None:
        raise DocumentDeletionConflict("A deletion request already exists for this document.")

    deletion = DocumentDeletion(
        document_id=document.id,
        owner_id=document.owner_id,
        source_path=document.source_path,
        status="PENDING",
        attempts=0,
        max_attempts=DELETION_MAX_ATTEMPTS,
    )
    db.add(deletion)
    remove_document_graph(db, document.id)
    db.delete(document)
    return deletion


def process_document_deletion(document_id: str, force: bool = False) -> dict:
    now = utc_now()
    lease_owner = str(uuid4())

    try:
        with database.SessionLocal() as db:
            job = db.get(DocumentDeletion, document_id)
            if job is None:
                return {"document_id": document_id, "status": "MISSING"}
            if job.status == "COMPLETED":
                return {"document_id": document_id, "status": "COMPLETED", "vectors_deleted": True}
            if force and job.status == "FAILED":
                previous_error = job.last_error
                job.status = "PENDING"
                job.attempts = 0
                job.next_attempt_at = None
                job.last_error = (
                    {
                        "error_code": "MANUAL_RETRY",
                        "error_type": "DocumentDeletion",
                        "error_message": "Cleanup was retried by an authorized delete request.",
                        "previous_error": previous_error,
                    }
                    if previous_error is not None
                    else None
                )
                db.commit()
            elif force and job.status == "PENDING" and job.next_attempt_at is not None:
                job.next_attempt_at = None
                db.commit()

            changed = db.execute(
                update(DocumentDeletion)
                .where(
                    DocumentDeletion.document_id == document_id,
                    DocumentDeletion.attempts < DocumentDeletion.max_attempts,
                    or_(
                        and_(
                            DocumentDeletion.status == "PENDING",
                            or_(
                                DocumentDeletion.next_attempt_at.is_(None),
                                DocumentDeletion.next_attempt_at <= now,
                            ),
                        ),
                        and_(
                            DocumentDeletion.status == "PROCESSING",
                            DocumentDeletion.lease_expires_at <= now,
                        ),
                    ),
                )
                .values(
                    status="PROCESSING",
                    attempts=DocumentDeletion.attempts + 1,
                    lease_owner=lease_owner,
                    lease_expires_at=now + timedelta(seconds=DELETION_LEASE_SECONDS),
                    next_attempt_at=None,
                    updated_at=now,
                )
                .execution_options(synchronize_session=False)
            ).rowcount
            db.commit()
            if changed != 1:
                current = db.get(DocumentDeletion, document_id)
                return {
                    "document_id": document_id,
                    "status": current.status if current is not None else "MISSING",
                }
            job = db.get(DocumentDeletion, document_id)
            source_path = job.source_path if job is not None else None
    except Exception as exc:
        logger.error(
            "Could not claim document deletion %s (%s).",
            document_id,
            type(exc).__name__,
        )
        return {"document_id": document_id, "status": "PENDING"}

    stopped = Event()
    heartbeat = Thread(
        target=_heartbeat_deletion,
        args=(document_id, lease_owner, stopped),
        daemon=True,
    )
    heartbeat.start()
    stage = "vectors"
    try:
        vectors_deleted = retriever.delete_document(document_id)
        if not vectors_deleted:
            raise RuntimeError("Vector deletion did not complete.")

        stage = "storage"
        remove_source(source_path)

        stage = "finalize"
        with database.SessionLocal() as db:
            completed = db.execute(
                update(DocumentDeletion)
                .where(
                    DocumentDeletion.document_id == document_id,
                    DocumentDeletion.status == "PROCESSING",
                    DocumentDeletion.lease_owner == lease_owner,
                )
                .values(
                    status="COMPLETED",
                    lease_owner=None,
                    lease_expires_at=None,
                    next_attempt_at=None,
                    last_error=None,
                    updated_at=utc_now(),
                )
                .execution_options(synchronize_session=False)
            ).rowcount
            if completed != 1:
                raise RuntimeError("The deletion lease was lost before cleanup completed.")
            db.commit()
    except Exception as exc:
        _record_cleanup_failure(document_id, lease_owner, stage, exc)
        return _current_status(document_id)
    finally:
        stopped.set()
        heartbeat.join(timeout=DELETION_HEARTBEAT_SECONDS + 1)

    state.documents.pop(document_id, None)
    state.chunks[:] = [
        chunk for chunk in state.chunks
        if chunk.get("document_id") != document_id
    ]
    from .knowledge_graph import delete_document_graph

    delete_document_graph(document_id)
    return {
        "document_id": document_id,
        "status": "COMPLETED",
        "vectors_deleted": vectors_deleted,
    }


def _heartbeat_deletion(document_id: str, lease_owner: str, stopped: Event) -> None:
    while not stopped.wait(DELETION_HEARTBEAT_SECONDS):
        now = utc_now()
        try:
            with database.SessionLocal() as db:
                renewed = db.execute(
                    update(DocumentDeletion)
                    .where(
                        DocumentDeletion.document_id == document_id,
                        DocumentDeletion.status == "PROCESSING",
                        DocumentDeletion.lease_owner == lease_owner,
                    )
                    .values(
                        lease_expires_at=now + timedelta(seconds=DELETION_LEASE_SECONDS),
                        updated_at=now,
                    )
                    .execution_options(synchronize_session=False)
                ).rowcount
                db.commit()
                if renewed != 1:
                    logger.error("Document deletion lease was lost for %s.", document_id)
                    return
        except Exception as exc:
            logger.error(
                "Could not renew document deletion lease for %s (%s).",
                document_id,
                type(exc).__name__,
            )


def _record_cleanup_failure(
    document_id: str,
    lease_owner: str,
    stage: str,
    exc: Exception,
) -> None:
    now = utc_now()
    error_codes = {
        "vectors": "VECTOR_DELETE_FAILED",
        "storage": "STORAGE_DELETE_FAILED",
        "finalize": "DELETION_FINALIZE_FAILED",
    }
    try:
        with database.SessionLocal() as db:
            job = db.get(DocumentDeletion, document_id)
            if (
                job is None
                or job.status != "PROCESSING"
                or job.lease_owner != lease_owner
            ):
                return
            terminal = job.attempts >= job.max_attempts
            job.status = "FAILED" if terminal else "PENDING"
            job.lease_owner = None
            job.lease_expires_at = None
            job.next_attempt_at = (
                None
                if terminal
                else now + timedelta(seconds=min(5 * (2 ** max(job.attempts - 1, 0)), 60))
            )
            job.last_error = {
                "error_code": error_codes[stage],
                "error_type": type(exc).__name__,
                "error_message": "Document cleanup failed and will be retried when possible.",
                "stage": stage,
            }
            job.updated_at = now
            db.commit()
    except Exception as record_error:
        logger.error(
            "Could not persist document deletion failure for %s at %s (%s; %s).",
            document_id,
            stage,
            type(exc).__name__,
            type(record_error).__name__,
        )
        return

    logger.warning(
        "Document deletion cleanup for %s failed at %s (%s).",
        document_id,
        stage,
        type(exc).__name__,
    )


def _current_status(document_id: str) -> dict:
    try:
        with database.SessionLocal() as db:
            job = db.get(DocumentDeletion, document_id)
            return {
                "document_id": document_id,
                "status": job.status if job is not None else "MISSING",
            }
    except Exception as exc:
        logger.error(
            "Could not read document deletion status for %s (%s).",
            document_id,
            type(exc).__name__,
        )
        return {"document_id": document_id, "status": "PROCESSING"}


def recover_document_deletions() -> dict[str, int]:
    now = utc_now()
    with database.SessionLocal() as db:
        exhausted = db.execute(
            update(DocumentDeletion)
            .where(
                DocumentDeletion.status == "PROCESSING",
                DocumentDeletion.lease_expires_at <= now,
                DocumentDeletion.attempts >= DocumentDeletion.max_attempts,
            )
            .values(
                status="FAILED",
                lease_owner=None,
                lease_expires_at=None,
                last_error={
                    "error_code": "DELETION_RETRIES_EXHAUSTED",
                    "error_type": "RecoveryLimit",
                    "error_message": "Document cleanup exceeded its bounded retry limit.",
                },
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        ).rowcount
        db.commit()
        due_ids = db.scalars(
            select(DocumentDeletion.document_id)
            .where(
                DocumentDeletion.attempts < DocumentDeletion.max_attempts,
                or_(
                    and_(
                        DocumentDeletion.status == "PENDING",
                        or_(
                            DocumentDeletion.next_attempt_at.is_(None),
                            DocumentDeletion.next_attempt_at <= now,
                        ),
                    ),
                    and_(
                        DocumentDeletion.status == "PROCESSING",
                        DocumentDeletion.lease_expires_at <= now,
                    ),
                ),
            )
            .limit(DELETION_BATCH_SIZE)
        ).all()
        db.commit()

    completed = pending = failed = 0
    for document_id in due_ids:
        result = process_document_deletion(document_id)
        if result["status"] == "COMPLETED":
            completed += 1
        elif result["status"] == "FAILED":
            failed += 1
        else:
            pending += 1
    return {
        "completed": completed,
        "pending": pending,
        "failed": failed + max(exhausted, 0),
    }
