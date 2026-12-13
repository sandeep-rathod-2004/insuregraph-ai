import os
import subprocess
import sys
from pathlib import Path

from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session

from app.db_models import (
    ChatConversation,
    ChatMessage,
    Document,
    DocumentDeletion,
    ProcessingJob,
    WorkflowRun,
    utc_now,
)


def test_active_job_migration_preserves_rows_and_reconciles_duplicates(tmp_path):
    backend_path = Path(__file__).resolve().parents[1]
    database_path = tmp_path / "migration-test.sqlite"
    database_url = URL.create("sqlite", database=str(database_path)).render_as_string(
        hide_password=False
    )
    environment = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE", "HOME")
        if key in os.environ
    }
    environment.update({
        "PYTHONPATH": str(backend_path),
        "PYTHON_DOTENV_DISABLED": "1",
        "APP_ENV": "test",
        "DATABASE_URL": database_url,
        "DATABASE_AUTO_CREATE": "false",
    })

    def run_alembic(*arguments):
        result = subprocess.run(
            [sys.executable, "-m", "alembic", *arguments],
            cwd=backend_path,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert result.returncode == 0, f"Alembic command failed with exit code {result.returncode}."

    run_alembic("upgrade", "42ab319fed10")
    engine = create_engine(database_url)
    try:
        with Session(engine) as db:
            document = Document(
                id="migration-reconcile-document",
                filename="migration.txt",
                status="QUEUED",
                task_id="migration-current-job",
            )
            db.add_all([
                document,
                ProcessingJob(
                    id="migration-old-job",
                    document_id=document.id,
                    status="PROCESSING",
                    attempts=2,
                    max_attempts=3,
                    last_error={"error_code": "PREVIOUS_ERROR"},
                ),
                ProcessingJob(
                    id="migration-current-job",
                    document_id=document.id,
                    status="QUEUED",
                    attempts=1,
                    max_attempts=3,
                ),
            ])
            db.execute(
                text(
                    "INSERT INTO workflow_runs "
                    "(id, owner_id, question, status, trace, result, error, created_at) "
                    "VALUES (:id, NULL, :question, :status, :trace, NULL, NULL, :created_at)"
                ),
                {
                    "id": "legacy-workflow",
                    "question": "legacy migration test",
                    "status": "PROCESSING",
                    "trace": "[]",
                    "created_at": "2025-01-01 00:00:00",
                },
            )
            db.commit()

        run_alembic("upgrade", "head")

        with Session(engine) as db:
            jobs = db.scalars(
                select(ProcessingJob)
                .where(ProcessingJob.document_id == "migration-reconcile-document")
                .order_by(ProcessingJob.id)
            ).all()
            document = db.get(Document, "migration-reconcile-document")
            assert len(jobs) == 2
            assert document.task_id == "migration-current-job"
            assert db.get(ProcessingJob, "migration-current-job").status == "QUEUED"
            superseded = db.get(ProcessingJob, "migration-old-job")
            assert superseded.status == "FAILED"
            assert superseded.attempts == 2
            assert superseded.last_error["previous_error"] == {"error_code": "PREVIOUS_ERROR"}
            assert db.get(DocumentDeletion, "migration-reconcile-document") is None
            legacy_workflow = db.get(WorkflowRun, "legacy-workflow")
            assert legacy_workflow.status == "PROCESSING"
            assert legacy_workflow.error_code is None
            assert legacy_workflow.heartbeat_at is None

            workflow = WorkflowRun(
                id="migration-workflow",
                question="migration test",
                status="FAILED",
                error="Workflow execution failed.",
                error_code="workflow_failed",
                error_type="RuntimeError",
                heartbeat_at=utc_now(),
            )
            deletion = DocumentDeletion(
                document_id="migration-deletion",
                status="PENDING",
                attempts=0,
                max_attempts=5,
            )
            db.add_all([workflow, deletion])
            db.commit()
            assert db.get(WorkflowRun, "migration-workflow").error_code == "workflow_failed"
            assert db.get(WorkflowRun, "migration-workflow").heartbeat_at is not None
            assert db.get(DocumentDeletion, "migration-deletion").status == "PENDING"
    finally:
        engine.dispose()


def test_chat_conversation_migration_preserves_and_groups_legacy_messages(tmp_path):
    backend_path = Path(__file__).resolve().parents[1]
    database_path = tmp_path / "chat-migration-test.sqlite"
    database_url = URL.create("sqlite", database=str(database_path)).render_as_string(
        hide_password=False
    )
    environment = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE", "HOME")
        if key in os.environ
    }
    environment.update({
        "PYTHONPATH": str(backend_path),
        "PYTHON_DOTENV_DISABLED": "1",
        "APP_ENV": "test",
        "DATABASE_URL": database_url,
        "DATABASE_AUTO_CREATE": "false",
    })

    def run_alembic(*arguments):
        result = subprocess.run(
            [sys.executable, "-m", "alembic", *arguments],
            cwd=backend_path,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert result.returncode == 0, f"Alembic command failed with exit code {result.returncode}."

    run_alembic("upgrade", "74d2f6a91c30")
    engine = create_engine(database_url)
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO chat_messages "
                    "(id, owner_id, question, answer, generation_mode, sources, created_at) "
                    "VALUES (:id, NULL, :question, :answer, :mode, '[]', :created_at)"
                ),
                [
                    {
                        "id": "legacy-chat-1",
                        "question": "What does this policy cover?",
                        "answer": "It covers fire damage.",
                        "mode": "legacy",
                        "created_at": "2026-01-01 10:00:00",
                    },
                    {
                        "id": "legacy-chat-2",
                        "question": "What is the deductible?",
                        "answer": "The deductible is $500.",
                        "mode": "legacy",
                        "created_at": "2026-01-01 10:01:00",
                    },
                ],
            )

        run_alembic("upgrade", "head")

        with Session(engine) as db:
            messages = db.scalars(
                select(ChatMessage).order_by(ChatMessage.created_at, ChatMessage.id)
            ).all()
            assert len(messages) == 2
            assert messages[0].question == "What does this policy cover?"
            assert messages[0].answer == "It covers fire damage."
            assert messages[0].conversation_id == messages[1].conversation_id
            conversation = db.get(ChatConversation, messages[0].conversation_id)
            assert conversation is not None
            assert conversation.title == "What does this policy cover?"
            assert conversation.owner_id is None
    finally:
        engine.dispose()
