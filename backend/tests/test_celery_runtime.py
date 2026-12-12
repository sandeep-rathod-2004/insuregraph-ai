from types import SimpleNamespace

from celery import Celery

from app.celery_app import _redis_tls_options


def test_postgres_urls_select_psycopg_three_driver():
    from app.config import _database_url

    assert _database_url("postgres://user:pass@db.example/app") == (
        "postgresql+psycopg://user:pass@db.example/app"
    )
    assert _database_url("postgresql://user:pass@db.example/app") == (
        "postgresql+psycopg://user:pass@db.example/app"
    )
    assert _database_url("postgresql+psycopg://user:pass@db.example/app") == (
        "postgresql+psycopg://user:pass@db.example/app"
    )


def test_cors_configuration_requires_exact_origins():
    import pytest

    from app.config import _cors_origins

    assert _cors_origins("https://app.example, http://localhost:5173") == [
        "https://app.example",
        "http://localhost:5173",
    ]
    for invalid in (
        "*",
        "https://*.example",
        "https://app.example/",
        "https://app.example/path",
        "ftp://app.example",
    ):
        with pytest.raises(ValueError, match="CORS_ORIGINS"):
            _cors_origins(invalid)


def test_rediss_tls_requires_certificate_verification():
    import ssl

    assert _redis_tls_options("rediss://user:pass@valkey.example:1234/0") == {
        "ssl_cert_reqs": ssl.CERT_REQUIRED,
    }
    assert _redis_tls_options("redis://localhost:6379/0") is None


def test_celery_registers_document_processing_task_and_preserves_recovery_settings():
    from app.celery_app import celery_app

    celery_app.loader.import_default_modules()

    assert isinstance(celery_app, Celery)
    assert "app.process_document" in celery_app.tasks
    assert celery_app.conf.task_acks_late is True
    assert celery_app.conf.task_reject_on_worker_lost is True
    assert celery_app.conf.task_acks_on_failure_or_timeout is True
    assert celery_app.conf.worker_prefetch_multiplier == 1
    assert celery_app.conf.broker_transport_options["visibility_timeout"] == celery_app.conf.visibility_timeout


def test_worker_recovery_thread_is_not_duplicated_and_stops_gracefully(monkeypatch):
    import app.celery_app as celery_module
    import app.processing_jobs as processing_jobs

    current = celery_module._recovery_thread
    if current is not None and current.is_alive():
        celery_module._recovery_stop.set()
        current.join(timeout=2)
    monkeypatch.setattr(celery_module, "_recovery_thread", None)
    monkeypatch.setattr(celery_module, "PROCESSING_RECOVERY_INTERVAL_SECONDS", 0.01)
    celery_module._recovery_stop.clear()
    calls = []
    monkeypatch.setattr(processing_jobs, "recover_processing_jobs", lambda: calls.append("recover") or {})
    sender = SimpleNamespace(app=celery_module.celery_app)

    try:
        celery_module.recover_jobs_on_worker_start(sender=sender)
        recovery_thread = celery_module._recovery_thread
        celery_module.recover_jobs_on_worker_start(sender=sender)

        assert recovery_thread is celery_module._recovery_thread
        assert recovery_thread.is_alive()
        assert calls == ["recover", "recover"]
    finally:
        celery_module.stop_job_recovery_on_worker_shutdown(sender=sender)

    assert not recovery_thread.is_alive()
