import logging
import re
import traceback
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from threading import Event, Thread

from sqlalchemy import func, update

from . import database
from .db_models import WorkflowRun, utc_now
from .providers import ProviderError

logger = logging.getLogger("insuregraph.workflow_runs")

WORKFLOW_STALE_AFTER_SECONDS = 3600
WORKFLOW_HEARTBEAT_SECONDS = 30
_SAFE_ERROR_CODE = re.compile(r"^[a-zA-Z0-9_]{1,80}$")


def _failure_code(exc: Exception) -> str:
    code = exc.code if isinstance(exc, ProviderError) else "workflow_failed"
    if not isinstance(code, str) or not _SAFE_ERROR_CODE.fullmatch(code):
        return "workflow_failed"
    return code


def _safe_frames(exc: Exception) -> list[str]:
    return [
        f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}"
        for frame in traceback.extract_tb(exc.__traceback__)
    ]


def log_workflow_failure(run_id: str, phase: str, exc: Exception) -> None:
    logger.error(
        "Workflow run %s failed during %s (type=%s, frames=%s).",
        run_id,
        phase,
        type(exc).__name__,
        _safe_frames(exc),
    )


@contextmanager
def workflow_heartbeat(run_id: str):
    stopped = Event()
    thread = Thread(
        target=_refresh_workflow_heartbeat,
        args=(run_id, stopped),
        daemon=True,
    )
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join(timeout=WORKFLOW_HEARTBEAT_SECONDS + 1)


def _refresh_workflow_heartbeat(run_id: str, stopped: Event) -> None:
    while not stopped.wait(WORKFLOW_HEARTBEAT_SECONDS):
        now = utc_now()
        try:
            with database.SessionLocal() as db:
                changed = db.execute(
                    update(WorkflowRun)
                    .where(
                        WorkflowRun.id == run_id,
                        WorkflowRun.status == "PROCESSING",
                    )
                    .values(heartbeat_at=now)
                    .execution_options(synchronize_session=False)
                ).rowcount
                db.commit()
                if changed != 1:
                    return
        except Exception as exc:
            logger.error(
                "Could not renew workflow heartbeat for %s (%s).",
                run_id,
                type(exc).__name__,
            )


def record_workflow_failure(run_id: str, exc: Exception) -> bool:
    error_code = _failure_code(exc)
    error_type = type(exc).__name__[:80]
    log_workflow_failure(run_id, "execution", exc)
    try:
        with database.SessionLocal() as db:
            changed = db.execute(
                update(WorkflowRun)
                .where(
                    WorkflowRun.id == run_id,
                    WorkflowRun.status == "PROCESSING",
                )
                .values(
                    status="FAILED",
                    error="Workflow execution failed.",
                    error_code=error_code,
                    error_type=error_type,
                )
                .execution_options(synchronize_session=False)
            ).rowcount
            db.commit()
            return changed == 1
    except Exception as persistence_error:
        log_workflow_failure(run_id, "failure_recording", persistence_error)
        return False


def recover_stale_workflows(
    stale_after_seconds: int = WORKFLOW_STALE_AFTER_SECONDS,
) -> int:
    now = utc_now()
    cutoff = now - timedelta(seconds=stale_after_seconds)
    try:
        with database.SessionLocal() as db:
            changed = db.execute(
                update(WorkflowRun)
                .where(
                    WorkflowRun.status == "PROCESSING",
                    func.coalesce(WorkflowRun.heartbeat_at, WorkflowRun.created_at) <= cutoff,
                )
                .values(
                    status="FAILED",
                    error="Workflow was interrupted before completion.",
                    error_code="workflow_interrupted",
                    error_type="RecoveryTimeout",
                )
                .execution_options(synchronize_session=False)
            ).rowcount
            db.commit()
            return changed
    except Exception as exc:
        log_workflow_failure("background-recovery", "stale_run_recovery", exc)
        return 0
