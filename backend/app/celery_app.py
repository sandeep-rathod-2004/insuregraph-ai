import logging
import ssl
from threading import Event, Thread

from celery import Celery
from celery.signals import worker_ready, worker_shutting_down

from .config import REDIS_URL
from .processing_jobs import (
    PROCESSING_LEASE_SECONDS,
    PROCESSING_RECOVERY_INTERVAL_SECONDS,
)

logger = logging.getLogger("insuregraph.celery")
_recovery_stop = Event()
_recovery_thread: Thread | None = None

def _redis_tls_options(redis_url: str) -> dict | None:
    if redis_url.startswith("rediss://"):
        return {"ssl_cert_reqs": ssl.CERT_REQUIRED}
    return None


_redis_tls = _redis_tls_options(REDIS_URL)
celery_app = Celery(
    "insuregraph",
    broker=REDIS_URL,
    backend=REDIS_URL,
    include=["app.tasks"],
)
_celery_config = {
    "task_serializer": "json",
    "result_serializer": "json",
    "accept_content": ["json"],
    "task_acks_late": True,
    "task_reject_on_worker_lost": True,
    "task_acks_on_failure_or_timeout": True,
    "worker_prefetch_multiplier": 1,
    "task_track_started": True,
    "worker_cancel_long_running_tasks_on_connection_loss": True,
    "broker_transport_options": {
        "socket_connect_timeout": 5,
        "socket_timeout": 5,
        "visibility_timeout": PROCESSING_LEASE_SECONDS,
    },
    "result_backend_transport_options": {"visibility_timeout": PROCESSING_LEASE_SECONDS},
    "visibility_timeout": PROCESSING_LEASE_SECONDS,
}
if _redis_tls is not None:
    _celery_config["broker_use_ssl"] = _redis_tls
    _celery_config["redis_backend_use_ssl"] = _redis_tls
celery_app.conf.update(**_celery_config)


@worker_ready.connect
def recover_jobs_on_worker_start(sender=None, **_kwargs) -> None:
    global _recovery_thread
    if sender is not None and getattr(sender, "app", None) is not celery_app:
        return
    from .processing_jobs import recover_processing_jobs

    try:
        result = recover_processing_jobs()
        logger.info("Worker startup processing-job recovery: %s", result)
    except Exception:
        logger.exception("Worker startup processing-job recovery failed.")
    if _recovery_thread is not None and _recovery_thread.is_alive():
        return

    _recovery_stop.clear()

    def recovery_loop() -> None:
        while not _recovery_stop.wait(PROCESSING_RECOVERY_INTERVAL_SECONDS):
            try:
                result = recover_processing_jobs()
                logger.info("Periodic worker processing-job recovery: %s", result)
            except Exception:
                logger.exception("Periodic worker processing-job recovery failed.")

    _recovery_thread = Thread(target=recovery_loop, name="processing-job-recovery", daemon=True)
    _recovery_thread.start()


@worker_shutting_down.connect
def stop_job_recovery_on_worker_shutdown(sender=None, **_kwargs) -> None:
    if sender is not None and getattr(sender, "app", None) is not celery_app:
        return
    _recovery_stop.set()
    if _recovery_thread is not None:
        _recovery_thread.join(timeout=PROCESSING_RECOVERY_INTERVAL_SECONDS + 1)
