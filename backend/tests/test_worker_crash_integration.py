import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from redis import Redis
from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker


CRASH_TEST_CONFIRMATION = "I_CONFIRM_DEDICATED_DISPOSABLE_POSTGRES_AND_REDIS"


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    if host.casefold() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_crash_test_targets(environment: dict[str, str]) -> tuple[str, str]:
    database_url = environment.get("INSUREGRAPH_CRASH_TEST_DATABASE_URL", "").strip()
    redis_url = environment.get("INSUREGRAPH_CRASH_TEST_REDIS_URL", "").strip()
    confirmation = environment.get("INSUREGRAPH_CRASH_TEST_CONFIRMATION", "")
    if not database_url or not redis_url:
        raise ValueError("Dedicated crash-test PostgreSQL and Redis URLs are required.")
    if confirmation != CRASH_TEST_CONFIRMATION:
        raise ValueError("Explicit confirmation of disposable crash-test resources is required.")

    try:
        database = make_url(database_url)
        redis = make_url(redis_url)
    except Exception:
        raise ValueError("Crash-test service URLs are malformed.") from None

    if database.drivername not in {"postgresql", "postgresql+psycopg"}:
        raise ValueError("The crash-test database must use PostgreSQL.")
    if not _is_loopback_host(database.host):
        raise ValueError("Crash-test services must use dedicated loopback endpoints.")
    database_name = (database.database or "").casefold()
    if not re.search(r"(?:^|[_-])(test|crash|disposable)(?:$|[_-])", database_name):
        raise ValueError("The crash-test database name must identify a test or disposable database.")

    if redis.drivername not in {"redis", "rediss"}:
        raise ValueError("The crash-test broker must use Redis or Redis TLS.")
    if not _is_loopback_host(redis.host):
        raise ValueError("Crash-test services must use dedicated loopback endpoints.")

    targets = " ".join(
        (database.host or "", database_name, redis.host or "", redis.database or "")
    ).casefold()
    if re.search(r"supabase|aiven|upstash|render|(?:^|[^a-z])(prod|production|shared)(?:$|[^a-z])", targets):
        raise ValueError("Production and shared crash-test targets are not permitted.")
    return database_url, redis_url


def _test_subprocess_environment(
    database_url: str,
    redis_url: str,
    backend_path: str,
    data_dir: Path,
) -> dict[str, str]:
    inherited_keys = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE", "HOME")
    environment = {key: os.environ[key] for key in inherited_keys if key in os.environ}
    environment.update({
        "PYTHONPATH": backend_path,
        "PYTHONUNBUFFERED": "1",
        "PYTHON_DOTENV_DISABLED": "1",
        "APP_ENV": "test",
        "DATABASE_URL": database_url,
        "DATABASE_AUTO_CREATE": "false",
        "REDIS_URL": redis_url,
        "CELERY_ENABLED": "true",
        "AUTH_ENABLED": "false",
        "STORAGE_BACKEND": "local",
        "DATA_DIR": str(data_dir.resolve()),
        "ASYNC_PROCESSING_THRESHOLD_MB": "0",
        "PROCESSING_LEASE_SECONDS": "15",
        "PROCESSING_RECOVERY_INTERVAL_SECONDS": "1",
        "USE_SENTENCE_TRANSFORMERS": "false",
        "CHROMA_PERSIST_DIR": "",
        "NEO4J_URI": "",
        "GEMINI_API_KEY": "",
        "OPENAI_API_KEY": "",
        "SUPABASE_URL": "",
        "SUPABASE_SERVICE_ROLE_KEY": "",
        "SUPABASE_STORAGE_BUCKET": "",
        "INSUREGRAPH_RUN_LIVE_LLM_TESTS": "false",
    })
    return environment


def _psycopg_url(database_url: str):
    url = make_url(database_url)
    if url.drivername == "postgresql":
        return url.set(drivername="postgresql+psycopg")
    return url


def test_crash_recovery_requires_explicit_disposable_services():
    with pytest.raises(ValueError, match="Dedicated crash-test"):
        _validate_crash_test_targets({})


@pytest.mark.parametrize(
    "database_url,redis_url,error",
    [
        (
            "postgresql://db.supabase.co/insuregraph_test",
            "redis://127.0.0.1:56379/0",
            "loopback",
        ),
        (
            "postgresql://127.0.0.1:55432/insuregraph_crash_test",
            "rediss://cache.aivencloud.com:1234/0",
            "loopback",
        ),
        (
            "postgresql://127.0.0.1:55432/insuregraph_production",
            "redis://127.0.0.1:56379/0",
            "database name",
        ),
    ],
)
def test_crash_recovery_rejects_production_service_endpoints(database_url, redis_url, error):
    environment = {
        "INSUREGRAPH_CRASH_TEST_DATABASE_URL": database_url,
        "INSUREGRAPH_CRASH_TEST_REDIS_URL": redis_url,
        "INSUREGRAPH_CRASH_TEST_CONFIRMATION": CRASH_TEST_CONFIRMATION,
    }
    with pytest.raises(ValueError, match=error):
        _validate_crash_test_targets(environment)


def test_crash_recovery_accepts_confirmed_local_disposable_services():
    environment = {
        "INSUREGRAPH_CRASH_TEST_DATABASE_URL": "postgresql+psycopg://127.0.0.1:55432/insuregraph_crash_test",
        "INSUREGRAPH_CRASH_TEST_REDIS_URL": "redis://127.0.0.1:56379/0",
        "INSUREGRAPH_CRASH_TEST_CONFIRMATION": CRASH_TEST_CONFIRMATION,
    }
    assert _validate_crash_test_targets(environment)


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def test_real_celery_worker_crash_recovers_from_database_lease(tmp_path):
    if os.getenv("INSUREGRAPH_RUN_CRASH_RECOVERY_TESTS", "").lower() != "true":
        pytest.skip(
            "Crash recovery integration is opt-in and requires dedicated disposable local services."
        )

    try:
        database_url, redis_url = _validate_crash_test_targets(os.environ)
    except ValueError as exc:
        pytest.fail(str(exc), pytrace=False)

    from app.db_models import Document, DocumentChunk, GraphEdge, ProcessingJob
    from app.graph_store import remove_document_graph

    backend_path = str(Path(__file__).resolve().parents[1])
    log_directory = tmp_path / "crash-recovery-logs"
    log_directory.mkdir(parents=True, exist_ok=True)
    report_path = log_directory / "crash-recovery-report.json"
    process_environment = _test_subprocess_environment(
        database_url,
        redis_url,
        backend_path,
        tmp_path / "uploaded-data",
    )
    database_engine = create_engine(_psycopg_url(database_url), pool_pre_ping=True)
    session_factory = sessionmaker(bind=database_engine, autoflush=False, expire_on_commit=False)

    report: dict = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "database_target": "validated dedicated test endpoint",
        "redis_target": "validated dedicated test endpoint",
        "lease_seconds": 15,
        "recovery_poll_seconds": 1,
        "automatic_recovery": False,
        "kombu_manual_restore_used": False,
    }
    children: list[subprocess.Popen] = []
    log_handles = []
    document_id = None
    job_id = None
    api_base = None
    started = time.monotonic()

    def run_migration(arguments: list[str], log_name: str) -> subprocess.CompletedProcess:
        result = subprocess.run(
            [sys.executable, "-m", "alembic", *arguments],
            cwd=backend_path,
            env=process_environment,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if result.returncode != 0:
            (log_directory / log_name).write_text(
                f"Command failed with exit code {result.returncode}; output withheld.",
                encoding="utf-8",
            )
        assert result.returncode == 0, f"Alembic command failed with exit code {result.returncode}."
        return result

    def spawn(command: list[str], log_name: str) -> subprocess.Popen:
        handle = (log_directory / log_name).open("w", encoding="utf-8")
        log_handles.append(handle)
        process = subprocess.Popen(
            command,
            cwd=backend_path,
            env=process_environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        children.append(process)
        return process

    def wait_for_api(process: subprocess.Popen, url: str) -> None:
        import urllib.request

        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and process.poll() is None:
            try:
                with urllib.request.urlopen(url + "/api/health", timeout=1) as response:
                    if response.status == 200:
                        return
            except Exception:
                time.sleep(0.25)
        pytest.fail("FastAPI did not become healthy on the isolated integration database.")

    def start_worker(log_name: str) -> subprocess.Popen:
        worker_log = log_directory / log_name
        worker = spawn(
            [
                sys.executable,
                "-m",
                "celery",
                "-A",
                "app.celery_app:celery_app",
                "worker",
                "--pool=solo",
                "--concurrency=1",
                "--loglevel=INFO",
                "--without-gossip",
                "--without-mingle",
                f"--hostname=insuregraph-{uuid4().hex[:8]}@%h",
            ],
            log_name,
        )
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and worker.poll() is None:
            if worker_log.exists() and " ready." in worker_log.read_text(encoding="utf-8", errors="replace"):
                return worker
            time.sleep(0.05)
        pytest.fail(f"Celery worker did not become ready; see {log_directory / log_name}")

    def read_job(job_identifier: str) -> tuple[str | None, str | None]:
        with session_factory() as db:
            job = db.get(ProcessingJob, job_identifier)
            document = db.get(Document, document_id)
            return (job.status if job else None, document.status if document else None)

    try:
        process_environment["INSUREGRAPH_RUN_CRASH_RECOVERY_TESTS"] = "true"
        run_migration(["upgrade", "head"], "alembic-upgrade.log")
        run_migration(["check"], "alembic-check.log")
        with session_factory() as db:
            postgres_version = db.scalar(text("SELECT version()"))
            db.execute(text("SELECT 1"))
        redis_client = Redis.from_url(redis_url, socket_connect_timeout=5, socket_timeout=5)
        try:
            redis_client.ping()
            redis_version = redis_client.info("server").get("redis_version")
        finally:
            redis_client.close()
        report["postgres_version"] = postgres_version
        report["redis_version"] = redis_version
        report["migrations"] = "upgrade head and alembic check passed"
        report["services_ready_seconds"] = round(time.monotonic() - started, 3)

        api_port = _free_port()
        api_base = f"http://127.0.0.1:{api_port}"
        api_process = spawn(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(api_port),
                "--log-level",
                "info",
                "--no-access-log",
            ],
            "fastapi.log",
        )
        wait_for_api(api_process, api_base)
        report["fastapi_ready_seconds"] = round(time.monotonic() - started, 3)

        document_id = str(uuid4())
        content = b"Claim CLM-774 is assigned to Northwind Ltd. " * 180000
        import httpx

        response = httpx.post(
            api_base + "/api/documents/upload",
            files={"files": ("crash-recovery.txt", content, "text/plain")},
            timeout=90,
        )
        assert response.status_code == 200, "FastAPI rejected the real test document upload."
        document_result = response.json()["results"][0]
        document_id = document_result["id"]
        report["document_id"] = document_id
        report["uploaded_bytes"] = len(content)
        report["upload_status"] = document_result["status"]

        with session_factory() as db:
            document = db.get(Document, document_id)
            job = db.scalar(
                select(ProcessingJob).where(ProcessingJob.document_id == document_id)
            )
            assert document is not None
            assert job is not None, "The processing job was not durable before queue submission."
            job_id = job.id
            assert job.status == "QUEUED"
            assert job.attempts == 0
            assert document.status == "QUEUED"
        report["job_id"] = job_id
        report["job_persisted"] = True
        report["upload_to_publish_seconds"] = round(time.monotonic() - started, 3)

        first_worker = start_worker("worker-initial.log")
        report["initial_worker_ready_seconds"] = round(time.monotonic() - started, 3)

        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            job_status, document_status = read_job(job_id)
            if job_status == "PROCESSING" and document_status == "PROCESSING":
                break
            if first_worker.poll() is not None:
                pytest.fail("The initial worker exited before processing the uploaded document.")
            time.sleep(0.025)
        else:
            pytest.fail("The task never entered PROCESSING; the worker crash window was not reached.")

        processing_started = time.monotonic()
        report["processing_started_seconds"] = round(processing_started - started, 3)
        first_worker.kill()
        first_worker.wait(timeout=10)
        worker_killed = time.monotonic()
        report["worker_termination"] = "Popen.kill() force-terminated the active solo worker process"
        report["worker_killed_seconds"] = round(worker_killed - started, 3)
        replacement = start_worker("worker-replacement.log")
        report["replacement_ready_seconds"] = round(time.monotonic() - started, 3)

        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            job_status, document_status = read_job(job_id)
            if job_status == "COMPLETED" and document_status == "COMPLETED":
                break
            if replacement.poll() is not None:
                pytest.fail("The replacement worker exited before automatic recovery completed.")
            time.sleep(0.25)
        else:
            pytest.fail("The replacement worker did not recover and finish the stale processing job.")

        completed_at = time.monotonic()
        report["automatic_recovery"] = True
        report["recovery_duration_seconds"] = round(completed_at - worker_killed, 3)
        report["task_duration_seconds"] = round(completed_at - processing_started, 3)

        with session_factory() as db:
            document = db.get(Document, document_id)
            job = db.get(ProcessingJob, job_id)
            chunks = db.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            ).all()
            edges = db.scalars(
                select(GraphEdge).where(GraphEdge.document_id == document_id)
            ).all()
            assert document is not None and document.status == "COMPLETED"
            assert job is not None and job.status == "COMPLETED"
            assert job.attempts == 2
            assert job.last_error["error_code"] == "PROCESSING_LEASE_EXPIRED"
            assert len(chunks) == document.chunk_count
            assert len({chunk.chunk_index for chunk in chunks}) == len(chunks)
            edge_keys = {
                (edge.source_id, edge.target_id, edge.relation, edge.document_id)
                for edge in edges
            }
            assert len(edge_keys) == len(edges)
            report["final_document_status"] = document.status
            report["final_job_status"] = job.status
            report["job_attempts"] = job.attempts
            report["retained_recovery_error"] = job.last_error
            report["chunk_count"] = len(chunks)
            report["graph_edge_count"] = len(edges)
            report["unique_chunk_indexes"] = len({chunk.chunk_index for chunk in chunks})
            report["unique_graph_edge_keys"] = len(edge_keys)
        report["outcome"] = "PASSED"
    except Exception as exc:
        report["outcome"] = "FAILED"
        report["failure_type"] = type(exc).__name__
        report["failure_message"] = "See isolated crash-recovery logs for diagnostics."
        raise RuntimeError("Crash recovery integration failed; inspect its isolated logs.") from None
    finally:
        for process in children:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)
        for handle in log_handles:
            handle.flush()
            handle.close()
        if document_id is not None:
            try:
                with session_factory() as db:
                    document = db.get(Document, document_id)
                    if document is not None:
                        stored_source = Path(document.source_path).resolve() if document.source_path else None
                        remove_document_graph(db, document_id)
                        db.delete(document)
                        db.commit()
                        data_root = Path(process_environment["DATA_DIR"]).resolve()
                        if stored_source is not None and data_root in stored_source.parents:
                            stored_source.unlink(missing_ok=True)
                report["database_cleanup"] = "test document and dependent rows removed"
            except Exception:
                report["database_cleanup"] = "FAILED"
                pytest.fail("Crash-recovery test cleanup failed; inspect the dedicated test database.")
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["log_directory"] = str(log_directory)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("CRASH_RECOVERY_REPORT=" + json.dumps(report, sort_keys=True))
        database_engine.dispose()
