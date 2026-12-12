import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from app.config import (
    _app_env,
    _parse_bool,
    _production_config_errors,
    _validate_production_config,
)


@pytest.fixture
def production_config(tmp_path):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "InsureGraph test CA")])
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.now(timezone.utc))
        .not_valid_after(datetime.now(timezone.utc) + timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(private_key, hashes.SHA256())
    )
    ca_file = tmp_path / "test-ca.pem"
    ca_file.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))

    return {
        "DATABASE_URL": "postgresql+psycopg://app:secret@db.example:5432/insuregraph",
        "DATABASE_AUTO_CREATE": False,
        "PGSSLMODE": "verify-full",
        "PGSSLROOTCERT": str(ca_file),
        "AUTH_ENABLED": True,
        "JWT_SECRET": "test-only-jwt-secret-with-at-least-32-characters",
        "REDIS_URL": "rediss://default:secret@valkey.example:1234",
        "CELERY_ENABLED": True,
        "STORAGE_BACKEND": "supabase",
        "SUPABASE_URL": "https://project-ref.supabase.co",
        "SUPABASE_SERVICE_ROLE_KEY": "test-only-service-role-key",
        "SUPABASE_STORAGE_BUCKET": "private-documents",
        "CORS_ORIGINS": ["https://app.example"],
        "AI_PROVIDER": "gemini",
        "GEMINI_API_KEY": "test-only-gemini-key",
        "OPENAI_API_KEY": "",
    }


@pytest.mark.parametrize("value", ["development", "test", "production", " TEST "])
def test_app_env_accepts_supported_modes(value):
    assert _app_env(value) == value.strip().lower()


@pytest.mark.parametrize("value", ["", "dev", "prod", "staging", "production-like"])
def test_app_env_rejects_unsupported_modes(value):
    with pytest.raises(ValueError, match="APP_ENV"):
        _app_env(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("true", True), ("TRUE", True), (" false ", False), ("False", False)],
)
def test_strict_boolean_parser_accepts_only_boolean_literals(value, expected):
    assert _parse_bool("AUTH_ENABLED", value) is expected


@pytest.mark.parametrize("value", ["", "1", "0", "yes", "no", "on", "enabled"])
def test_strict_boolean_parser_rejects_ambiguous_values(value):
    with pytest.raises(ValueError, match="AUTH_ENABLED"):
        _parse_bool("AUTH_ENABLED", value)


@pytest.mark.parametrize(
    "name",
    ["DATABASE_AUTO_CREATE", "AUTH_ENABLED", "CELERY_ENABLED", "USE_SENTENCE_TRANSFORMERS"],
)
def test_all_boolean_settings_reject_non_boolean_literals(name):
    with pytest.raises(ValueError, match=name):
        _parse_bool(name, "1")


def test_valid_production_configuration_passes(production_config):
    _validate_production_config(production_config)


@pytest.mark.parametrize(
    ("key", "value", "expected_error"),
    [
        ("DATABASE_URL", "sqlite:///prod.db", "DATABASE_URL"),
        (
            "DATABASE_URL",
            "postgresql+psycopg://<user>:<password>@<host>:5432/<database>",
            "DATABASE_URL",
        ),
        (
            "DATABASE_URL",
            "postgresql+psycopg://app:password@db.example:not-a-port/insuregraph",
            "DATABASE_URL",
        ),
        (
            "DATABASE_URL",
            "postgresql+psycopg://app:password@db.example:65536/insuregraph",
            "DATABASE_URL",
        ),
        ("PGSSLMODE", "require", "verify-full"),
        ("PGSSLMODE", "verify-ca", "verify-full"),
        ("PGSSLROOTCERT", "", "trusted CA certificate"),
        ("PGSSLROOTCERT", "/nonexistent/ca.pem", "trusted CA certificate"),
        ("REDIS_URL", "redis://default:secret@localhost:6379/0", "rediss://"),
        ("REDIS_URL", "rediss://localhost:6379/0", "rediss://"),
        ("REDIS_URL", "rediss://default:secret@redis:6379/0", "rediss://"),
        ("DATABASE_AUTO_CREATE", True, "DATABASE_AUTO_CREATE"),
        ("AUTH_ENABLED", False, "AUTH_ENABLED"),
        ("CELERY_ENABLED", False, "CELERY_ENABLED"),
        ("STORAGE_BACKEND", "local", "STORAGE_BACKEND"),
        ("SUPABASE_URL", "http://project-ref.supabase.co", "SUPABASE_URL"),
        ("SUPABASE_URL", "https://<project-ref>.supabase.co", "SUPABASE_URL"),
        ("SUPABASE_SERVICE_ROLE_KEY", "", "SUPABASE_SERVICE_ROLE_KEY"),
        ("SUPABASE_STORAGE_BUCKET", "", "SUPABASE_STORAGE_BUCKET"),
        ("CORS_ORIGINS", [], "CORS_ORIGINS"),
        ("CORS_ORIGINS", ["http://app.example"], "CORS_ORIGINS"),
        ("CORS_ORIGINS", ["https://localhost"], "CORS_ORIGINS"),
        ("CORS_ORIGINS", ["https://*.example"], "CORS_ORIGINS"),
        ("CORS_ORIGINS", ["https://app.example/path"], "CORS_ORIGINS"),
        ("JWT_SECRET", "short-secret", "JWT_SECRET"),
        ("JWT_SECRET", "REPLACE_WITH_A_SECRET_THAT_IS_LONG_ENOUGH", "JWT_SECRET"),
        ("GEMINI_API_KEY", "", "AI provider API key"),
    ],
)
def test_production_validation_rejects_unsafe_or_incomplete_settings(
    production_config, key, value, expected_error
):
    production_config[key] = value
    errors = _production_config_errors(production_config)
    assert any(expected_error in error for error in errors)


@pytest.mark.parametrize(
    ("provider", "selected_key", "other_key"),
    [
        ("gemini", "GEMINI_API_KEY", "OPENAI_API_KEY"),
        ("openai", "OPENAI_API_KEY", "GEMINI_API_KEY"),
    ],
)
def test_production_requires_key_for_selected_ai_provider(
    production_config, provider, selected_key, other_key
):
    production_config["AI_PROVIDER"] = provider
    production_config[selected_key] = ""
    production_config[other_key] = "unused-test-key"
    assert any(
        "AI provider API key" in error
        for error in _production_config_errors(production_config)
    )


def test_postgres_url_sslmode_overrides_environment_mode(production_config):
    production_config["DATABASE_URL"] += "?sslmode=require"
    production_config["PGSSLMODE"] = "verify-full"

    assert any(
        "verify-full" in error
        for error in _production_config_errors(production_config)
    )


def test_duplicate_database_tls_options_are_rejected(production_config):
    production_config["DATABASE_URL"] = (
        "postgresql+psycopg://app:secret@db.example:5432/insuregraph"
        "?sslmode=verify-full&sslmode=require"
    )

    errors = _production_config_errors(production_config)

    assert any("duplicate sslmode" in error for error in errors)


def test_case_variant_database_tls_option_names_are_rejected(production_config):
    production_config["DATABASE_URL"] = (
        "postgresql+psycopg://app:secret@db.example:5432/insuregraph"
        "?SSLMODE=verify-full"
    )

    errors = _production_config_errors(production_config)

    assert any("option names must be lowercase" in error for error in errors)


def test_noncanonical_database_sslmode_is_rejected(production_config):
    production_config["DATABASE_URL"] = (
        "postgresql+psycopg://app:secret@db.example:5432/insuregraph"
        "?sslmode=VERIFY-FULL"
    )

    errors = _production_config_errors(production_config)

    assert any("sslmode=verify-full" in error for error in errors)


def test_malformed_postgres_url_is_rejected_without_echoing_credentials(production_config):
    production_config["DATABASE_URL"] = (
        "postgresql+psycopg://app:dummy-password@[invalid/insuregraph"
    )

    errors = _production_config_errors(production_config)

    assert any("DATABASE_URL" in error for error in errors)
    assert all("dummy-password" not in error for error in errors)


def test_production_validation_does_not_expose_secret_values(production_config):
    production_config["REDIS_URL"] = "redis://localhost:6379/0"
    with pytest.raises(ValueError) as error:
        _validate_production_config(production_config)

    message = str(error.value)
    assert "secret" not in message
    assert "test-only" not in message


def test_production_mode_fails_fast_when_config_module_loads():
    environment = os.environ.copy()
    environment["PYTHON_DOTENV_DISABLED"] = "1"
    environment.update({
        "APP_ENV": "production",
        "DATABASE_URL": "postgresql+psycopg://app:test-password@db.example:5432/insuregraph",
        "DATABASE_AUTO_CREATE": "false",
        "PGSSLMODE": "require",
        "PGSSLROOTCERT": "",
        "AUTH_ENABLED": "true",
        "JWT_SECRET": "isolated-test-secret-with-at-least-32-characters",
        "REDIS_URL": "rediss://default:test-password@valkey.example:1234",
        "CELERY_ENABLED": "true",
        "STORAGE_BACKEND": "supabase",
        "SUPABASE_URL": "https://project-ref.supabase.co",
        "SUPABASE_SERVICE_ROLE_KEY": "isolated-test-service-role-key",
        "SUPABASE_STORAGE_BUCKET": "private-documents",
        "CORS_ORIGINS": "https://app.example",
        "AI_PROVIDER": "gemini",
        "GEMINI_API_KEY": "isolated-test-api-key",
        "OPENAI_API_KEY": "",
    })
    for name in ("DATABASE_SSLROOTCERT", "GOOGLE_API_KEY"):
        environment.pop(name, None)

    backend_dir = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", "import app.config"],
        cwd=backend_dir,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "Invalid production configuration" in result.stderr
    assert "PostgreSQL TLS must use sslmode=verify-full" in result.stderr
    assert "trusted CA certificate" in result.stderr
    assert "isolated-test" not in result.stderr
