import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import func, select, text


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def test_real_celery_worker_crash_recovers_from_database_lease(tmp_path, monkeypatch):
    if os.getenv("INSUREGRAPH_RUN_CRASH_RECOVERY_TESTS", "").lower() != "true":
        pytest.skip(
            "Crash recovery integration is NOT VERIFIED; opt in with a dedicated PostgreSQL database and Redis instance."
        )

    from app.config import DATABASE_URL, REDIS_URL

    if not DATABASE_URL.startswith(("postgresql://", "postgresql+")):
        pytest.skip("Crash recovery integration requires a dedicated PostgreSQL DATABASE_URL.")

    from app import database
    from app.celery_app import celery_app
    from app.db_models import Document, DocumentChunk, GraphEdge, ProcessingJob
    from app.graph_store import remove_document_graph
    from app.processing_jobs import create_processing_job, dispatch_job
    from app.retrieval import retriever

    import app.processing_jobs as processing_jobs

    monkeypatch.setattr(processing_jobs, "PROCESSING_LEASE_SECONDS", 15)
    monkeypatch.setattr(processing_jobs, "PROCESSING_HEARTBEAT_SECONDS", 5)
    monkeypatch.setattr(processing_jobs, "PROCESSING_RECOVERY_INTERVAL_SECONDS", 1)
    celery_app.conf.update(
        broker_transport_options={**celery_app.conf.broker_transport_options, "visibility_timeout": 15},
        result_backend_transport_options={"visibility_timeout": 15},
        visibility_timeout=15,
    )

    backend_path = str(Path(__file__).resolve().parents[1])
    log_directory = Path(os.getenv("INSUREGRAPH_CRASH_RECOVERY_LOG_DIR", str(tmp_path)))
    log_directory.mkdir(parents=True, exist_ok=True)
    report_path = log_directory / "crash-recovery-report.json"
    process_environment = os.environ.copy()
    process_environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (backend_path, process_environment.get("PYTHONPATH", "")) if value
    )
    process_environment["CELERY_ENABLED"] = "true"
    process_environment["DATABASE_AUTO_CREATE"] = "false"
    process_environment["ASYNC_PROCESSING_THRESHOLD_MB"] = "0"
    process_environment["PROCESSING_LEASE_SECONDS"] = "15"
    process_environment["PROCESSING_RECOVERY_INTERVAL_SECONDS"] = "1"
    process_environment["USE_SENTENCE_TRANSFORMERS"] = "false"
    process_environment["CHROMA_PERSIST_DIR"] = ""
    process_environment["NEO4J_URI"] = ""

    report: dict = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "database_url_scheme": DATABASE_URL.split(":", 1)[0],
        "redis_host": REDIS_URL.rsplit("@", 1)[-1],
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
        (log_directory / log_name).write_text(
            result.stdout + result.stderr,
            encoding="utf-8",
        )
        assert result.returncode == 0, f"alembic {' '.join(arguments)} failed; see {log_directory / log_name}"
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
        with database.SessionLocal() as db:
            job = db.get(ProcessingJob, job_identifier)
            document = db.get(Document, document_id)
            return (job.status if job else None, document.status if document else None)

    try:
        process_environment["DATA_DIR"] = str(tmp_path / "uploaded-data")
        process_environment["DATA_DIR"] = str(Path(process_environment["DATA_DIR"]).resolve())
        process_environment["INSUREGRAPH_RUN_CRASH_RECOVERY_TESTS"] = "true"
        process_environment["INSUREGRAPH_RUN_LIVE_LLM_TESTS"] = "false"
        run_migration(["upgrade", "head"], "alembic-upgrade.log")
        run_migration(["check"], "alembic-check.log")
        with database.SessionLocal() as db:
            postgres_version = db.scalar(text("SELECT version()"))
            db.execute(text("SELECT 1"))
        with celery_app.connection_for_write() as connection:
            connection.ensure_connection(max_retries=0)
            redis_version = connection.default_channel.client.info("server").get("redis_version")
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

        with database.SessionLocal() as db:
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

        with database.SessionLocal() as db:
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
        report["failure_message"] = str(exc)
        raise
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
                retriever.delete_document(document_id)
                with database.SessionLocal() as db:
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
