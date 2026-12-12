import pytest
import psycopg
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from sqlalchemy import create_engine, event
from sqlalchemy.engine import make_url
from urllib.parse import quote

import app.database as database


def test_production_engine_applies_tls_settings_from_environment(monkeypatch, tmp_path):
    ca_file = tmp_path / "trusted-ca.pem"
    ca_file.write_text("test-only")
    captured = {}
    monkeypatch.setattr(database, "PGSSLMODE", "verify-full")
    monkeypatch.setattr(database, "PGSSLROOTCERT", str(ca_file))
    monkeypatch.setattr(
        database,
        "create_engine",
        lambda url, **kwargs: captured.update(url=url, kwargs=kwargs) or object(),
    )

    database._create_database_engine(
        "postgresql+psycopg://app:password@db.example:5432/insuregraph"
        "?application_name=insuregraph"
    )

    assert captured["kwargs"]["connect_args"] == {
        "sslmode": "verify-full",
        "sslrootcert": str(ca_file),
    }
    assert captured["url"].query["application_name"] == "insuregraph"


def test_database_url_tls_parameters_take_precedence_without_duplicates(
    monkeypatch, tmp_path
):
    url_ca = tmp_path / "url-ca.pem"
    url_ca.write_text("test-only")
    captured = {}
    monkeypatch.setattr(database, "PGSSLMODE", "require")
    monkeypatch.setattr(database, "PGSSLROOTCERT", "/different/ca.pem")
    monkeypatch.setattr(
        database,
        "create_engine",
        lambda url, **kwargs: captured.update(url=url, kwargs=kwargs) or object(),
    )

    database._create_database_engine(
        "postgresql+psycopg://app:password@db.example:5432/insuregraph"
        f"?sslmode=verify-full&sslrootcert={url_ca}&application_name=insuregraph"
    )

    assert captured["url"].query["sslmode"] == "verify-full"
    assert captured["url"].query["sslrootcert"] == str(url_ca)
    assert captured["kwargs"]["connect_args"] == {}
    assert captured["url"].query["application_name"] == "insuregraph"


@pytest.mark.parametrize("tls_from_url", [False, True])
def test_sqlalchemy_builds_psycopg3_tls_connect_args_without_network_connection(
    tmp_path, monkeypatch, tls_from_url
):
    ca_file = tmp_path / "trusted-ca.pem"
    ca_file.write_text("test-only")
    monkeypatch.setattr(database, "PGSSLMODE", "verify-full")
    monkeypatch.setattr(database, "PGSSLROOTCERT", str(ca_file))

    url = "postgresql+psycopg://app:password@db.example:5432/insuregraph"
    if tls_from_url:
        encoded_ca = quote(str(ca_file), safe="")
        url += f"?sslmode=verify-full&sslrootcert={encoded_ca}"

    engine = database._create_database_engine(url)
    captured = {}

    class StopBeforeNetwork(Exception):
        pass

    def capture_connect_args(_dialect, _connection_record, _args, kwargs):
        captured.update(kwargs)
        raise StopBeforeNetwork

    event.listen(engine, "do_connect", capture_connect_args)
    try:
        with pytest.raises(StopBeforeNetwork):
            engine.connect()
    finally:
        engine.dispose()

    assert psycopg.__version__.split(".", 1)[0] == "3"
    dsn = make_conninfo(
        sslmode=captured["sslmode"],
        sslrootcert=captured["sslrootcert"],
    )
    psycopg_options = conninfo_to_dict(dsn)
    assert psycopg_options["sslmode"] == "verify-full"
    assert psycopg_options["sslrootcert"] == str(ca_file)


def test_url_sslmode_and_environment_ca_are_combined_without_duplicate_mode(
    monkeypatch, tmp_path
):
    ca_file = tmp_path / "environment-ca.pem"
    ca_file.write_text("test-only")
    captured = {}
    monkeypatch.setattr(database, "PGSSLMODE", "require")
    monkeypatch.setattr(database, "PGSSLROOTCERT", str(ca_file))
    monkeypatch.setattr(
        database,
        "create_engine",
        lambda url, **kwargs: captured.update(url=url, kwargs=kwargs) or object(),
    )

    database._create_database_engine(
        "postgresql+psycopg://app:password@db.example:5432/insuregraph"
        "?sslmode=verify-full"
    )

    assert captured["url"].query["sslmode"] == "verify-full"
    assert captured["kwargs"]["connect_args"] == {"sslrootcert": str(ca_file)}


def test_sqlite_connect_args_and_pragmas_remain_unchanged():
    assert database._database_connect_args(make_url("sqlite:///test.db")) == {
        "check_same_thread": False
    }

    isolated_engine = database._create_database_engine("sqlite://")
    try:
        with isolated_engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
            assert connection.exec_driver_sql("PRAGMA busy_timeout").scalar_one() == 10000
    finally:
        isolated_engine.dispose()


def test_malformed_database_url_fails_without_echoing_url():
    malformed_urls = [
        "postgresql+psycopg://user:dummy-password@db.example:not-a-port/insuregraph",
        "postgresql+psycopg://user:dummy-password@[invalid/insuregraph",
    ]
    for malformed_url in malformed_urls:
        with pytest.raises(ValueError, match="valid SQLAlchemy URL") as error:
            database._create_database_engine(malformed_url)

        assert "dummy-password" not in str(error.value)


def test_development_postgres_does_not_require_tls_options(monkeypatch):
    captured = {}
    monkeypatch.setattr(database, "PGSSLMODE", "")
    monkeypatch.setattr(database, "PGSSLROOTCERT", "")
    monkeypatch.setattr(
        database,
        "create_engine",
        lambda url, **kwargs: captured.update(url=url, kwargs=kwargs) or object(),
    )

    database._create_database_engine(
        "postgresql+psycopg://app:password@db.example:5432/insuregraph"
    )

    assert captured["kwargs"]["connect_args"] == {}
