import os
import subprocess
import sys
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


def test_user_preferences_migration_preserves_existing_users(tmp_path):
    backend_path = Path(__file__).resolve().parents[1]
    database_path = tmp_path / "user-preferences-migration.sqlite"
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

    run_alembic("upgrade", "c8f7a2b1d4e6")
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
                    "id": "legacy-settings-user",
                    "email": "legacy-settings@example.test",
                    "password_hash": "test",
                    "created_at": "2026-01-01 00:00:00",
                },
            )

        run_alembic("upgrade", "head")

        with engine.connect() as connection:
            preferences = connection.execute(
                text(
                    "SELECT preferences FROM users "
                    "WHERE id = 'legacy-settings-user'"
                )
            ).scalar_one()
            assert preferences == "{}"

        run_alembic("downgrade", "c8f7a2b1d4e6")
        with engine.connect() as connection:
            columns = connection.execute(text("PRAGMA table_info(users)")).mappings().all()
            assert "preferences" not in {item["name"] for item in columns}
            assert connection.execute(
                text("SELECT COUNT(*) FROM users")
            ).scalar_one() == 1
    finally:
        engine.dispose()
