import os
import subprocess
import sys
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


def test_first_class_golden_dataset_migration_backfills_legacy_examples(tmp_path):
    backend_path = Path(__file__).resolve().parents[1]
    database_path = tmp_path / "golden-dataset-migration.sqlite"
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
        assert result.returncode == 0, (
            f"Alembic command failed with exit code {result.returncode}.\n"
            f"{result.stdout}\n{result.stderr}"
        )

    run_alembic("upgrade", "a1f83e7c42b6")
    engine = create_engine(database_url)
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO users "
                    "(id, email, password_hash, is_active, created_at) "
                    "VALUES (:id, :email, :password_hash, 1, :created_at)"
                ),
                {
                    "id": "legacy-owner",
                    "email": "legacy-owner@example.test",
                    "password_hash": "test",
                    "created_at": "2026-01-01 00:00:00",
                },
            )
            connection.execute(
                text(
                    "INSERT INTO golden_examples "
                    "(id, owner_id, question, expected_answer, expected_keywords, "
                    "expected_entities, relevant_document_ids, created_at, "
                    "expected_extracted_entities, expected_relationships, "
                    "relevant_chunk_ids, extraction_text, evaluate_extraction, "
                    "dataset_version, top_k, min_score) "
                    "VALUES "
                    "(:id, :owner_id, :question, '', '[]', '[]', '[]', "
                    ":created_at, '[]', '[]', '[]', NULL, 0, "
                    ":dataset_version, 5, 0.0)"
                ),
                [
                    {
                        "id": "legacy-public-example",
                        "owner_id": None,
                        "question": "Public legacy question?",
                        "created_at": "2026-01-01 01:00:00",
                        "dataset_version": "legacy-public-v1",
                    },
                    {
                        "id": "legacy-owner-example",
                        "owner_id": "legacy-owner",
                        "question": "Owner legacy question?",
                        "created_at": "2026-01-01 02:00:00",
                        "dataset_version": "legacy-owner-v1",
                    },
                ],
            )

        run_alembic("upgrade", "head")

        with engine.connect() as connection:
            datasets = connection.execute(
                text(
                    "SELECT id, owner_id, scope_key, name, legacy "
                    "FROM golden_datasets ORDER BY scope_key"
                )
            ).mappings().all()
            assert len(datasets) == 2
            assert {item["scope_key"] for item in datasets} == {
                "public",
                "legacy-owner",
            }
            assert all(item["legacy"] == 1 for item in datasets)

            versions = connection.execute(
                text(
                    "SELECT dataset_id, version, status, corpus_mode "
                    "FROM golden_dataset_versions ORDER BY version"
                )
            ).mappings().all()
            assert {item["version"] for item in versions} == {
                "legacy-public-v1",
                "legacy-owner-v1",
            }
            assert all(item["status"] == "published" for item in versions)
            assert all(item["corpus_mode"] == "owner" for item in versions)

            examples = connection.execute(
                text(
                    "SELECT id, dataset_version, dataset_version_id "
                    "FROM golden_examples ORDER BY id"
                )
            ).mappings().all()
            assert len(examples) == 2
            assert all(item["dataset_version_id"] for item in examples)
            assert {
                item["dataset_version"] for item in examples
            } == {"legacy-public-v1", "legacy-owner-v1"}

        run_alembic("downgrade", "a1f83e7c42b6")
        with engine.connect() as connection:
            columns = connection.execute(text("PRAGMA table_info(golden_examples)")).mappings().all()
            assert "dataset_version_id" not in {item["name"] for item in columns}
            assert connection.execute(
                text("SELECT COUNT(*) FROM golden_examples")
            ).scalar_one() == 2
    finally:
        engine.dispose()
