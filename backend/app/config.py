import ipaddress
import os
import ssl
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from dotenv import load_dotenv

load_dotenv()

_APP_ENVS = {"development", "test", "production"}


def _positive_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value < 0:
        raise ValueError(f"{name} must not be negative.")
    return value


def _parse_bool(name: str, value: str) -> bool:
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"{name} must be 'true' or 'false'.")


def _boolean(name: str, default: str) -> bool:
    return _parse_bool(name, os.getenv(name, default))


def _app_env(value: str) -> str:
    environment = value.strip().lower()
    if environment not in _APP_ENVS:
        raise ValueError("APP_ENV must be 'development', 'test', or 'production'.")
    return environment


def _ai_provider(value: str) -> str:
    provider = value.strip().lower()
    if provider not in {"gemini", "openai"}:
        raise ValueError("AI_PROVIDER must be either 'gemini' or 'openai'.")
    return provider


def _database_url(value: str) -> str:
    if value.startswith("postgres://"):
        return "postgresql+psycopg://" + value[len("postgres://"):]
    if value.startswith("postgresql://"):
        return "postgresql+psycopg://" + value[len("postgresql://"):]
    return value


def _database_query_options(database_url: str, name: str) -> list[tuple[str, str]]:
    try:
        query = parse_qs(urlsplit(database_url).query, keep_blank_values=True)
    except ValueError:
        return []
    return [
        (key, value)
        for key, values in query.items()
        if key.casefold() == name.casefold()
        for value in values
    ]


def _database_tls_setting(database_url: str, name: str, environment_value: str) -> str:
    query_options = _database_query_options(database_url, name)
    value = query_options[0][1] if query_options else environment_value
    normalized = value.strip()
    if name == "sslmode":
        return normalized.lower()
    if name == "sslrootcert" and normalized:
        return str(Path(normalized).expanduser())
    return normalized


def _cors_origins(value: str) -> list[str]:
    origins = [origin.strip() for origin in value.split(",") if origin.strip()]
    for origin in origins:
        parsed = urlsplit(origin)
        if (
            "*" in origin
            or parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.path
            or parsed.query
            or parsed.fragment
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise ValueError("CORS_ORIGINS must contain exact http(s) origins without paths or wildcards.")
    return origins


def _is_placeholder(value: str) -> bool:
    normalized = value.strip().lower()
    return (
        not normalized
        or "<" in normalized
        or ">" in normalized
        or normalized.startswith(("replace_with", "your_", "changeme"))
    )


def _is_local_hostname(hostname: str) -> bool:
    normalized = hostname.rstrip(".").lower()
    if normalized in {"localhost", "redis", "valkey", "host.docker.internal"}:
        return True
    if normalized.endswith((".localhost", ".local")):
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _production_config_errors(values: Mapping[str, object]) -> list[str]:
    errors: list[str] = []

    if values["DATABASE_AUTO_CREATE"] is not False:
        errors.append("DATABASE_AUTO_CREATE must be false")
    if values["AUTH_ENABLED"] is not True:
        errors.append("AUTH_ENABLED must be true")
    if values["CELERY_ENABLED"] is not True:
        errors.append("CELERY_ENABLED must be true")
    if str(values["STORAGE_BACKEND"]).strip().lower() != "supabase":
        errors.append("STORAGE_BACKEND must be supabase")
    if str(values["AI_PROVIDER"]).strip().lower() not in {"gemini", "openai"}:
        errors.append("AI_PROVIDER must select a supported provider")

    database_url = str(values["DATABASE_URL"]).strip()
    try:
        database = make_url(database_url)
        parsed_database_url = urlsplit(database_url)
        database_username = database.username
        database_password = database.password
        database_hostname = parsed_database_url.hostname
        database_port = parsed_database_url.port
    except (ArgumentError, ValueError):
        database = None
        database_username = database_password = database_hostname = None
        database_port = None

    if (
        database is None
        or database.drivername != "postgresql+psycopg"
        or not database_hostname
        or not database.database
        or not database_username
        or not database_password
        or (database_port is not None and not 1 <= database_port <= 65535)
        or _is_placeholder(database_url)
    ):
        errors.append("DATABASE_URL must contain PostgreSQL/psycopg credentials and a database")
    else:
        url_sslmodes = _database_query_options(database_url, "sslmode")
        if any(key != "sslmode" for key, _value in url_sslmodes):
            errors.append("DATABASE_URL TLS option names must be lowercase")
        if len(url_sslmodes) > 1:
            errors.append("DATABASE_URL must not contain duplicate sslmode settings")
        sslmode = url_sslmodes[0][1] if url_sslmodes else str(values["PGSSLMODE"]).strip()
        if sslmode != "verify-full":
            errors.append("PostgreSQL TLS must use sslmode=verify-full")

        url_root_certs = _database_query_options(database_url, "sslrootcert")
        if any(key != "sslrootcert" for key, _value in url_root_certs):
            errors.append("DATABASE_URL TLS option names must be lowercase")
        if len(url_root_certs) > 1:
            errors.append("DATABASE_URL must not contain duplicate sslrootcert settings")
        root_cert = (
            url_root_certs[0][1]
            if url_root_certs
            else str(values["PGSSLROOTCERT"]).strip()
        )
        try:
            root_cert_path = Path(root_cert).expanduser()
            if (
                _is_placeholder(root_cert)
                or not root_cert_path.is_file()
                or not os.access(root_cert_path, os.R_OK)
            ):
                errors.append("PostgreSQL TLS requires a readable trusted CA certificate file")
            else:
                context = ssl.create_default_context(cafile=str(root_cert_path))
                if not context.get_ca_certs():
                    errors.append("PostgreSQL TLS requires a readable trusted CA certificate file")
        except (OSError, ValueError):
            errors.append("PostgreSQL TLS requires a readable trusted CA certificate file")
        except ssl.SSLError:
            errors.append("PostgreSQL TLS requires a valid trusted CA certificate file")

    redis_url = str(values["REDIS_URL"]).strip()
    try:
        redis = urlsplit(redis_url)
        redis_hostname = redis.hostname
        redis_password = redis.password
    except ValueError:
        redis = None
        redis_hostname = redis_password = None
    if (
        redis is None
        or redis.scheme != "rediss"
        or not redis_hostname
        or _is_local_hostname(redis_hostname)
        or not redis_password
        or _is_placeholder(redis_url)
    ):
        errors.append("REDIS_URL must be an authenticated rediss:// URL")

    supabase_url = str(values["SUPABASE_URL"]).strip()
    try:
        supabase = urlsplit(supabase_url)
        valid_supabase_url = (
            supabase.scheme == "https"
            and bool(supabase.hostname)
            and not _is_local_hostname(supabase.hostname)
            and supabase.path in {"", "/"}
            and not supabase.query
            and not supabase.fragment
            and supabase.username is None
            and supabase.password is None
            and not _is_placeholder(supabase_url)
        )
    except ValueError:
        valid_supabase_url = False
    if not valid_supabase_url:
        errors.append("SUPABASE_URL must be an HTTPS project origin")
    if _is_placeholder(str(values["SUPABASE_SERVICE_ROLE_KEY"])):
        errors.append("SUPABASE_SERVICE_ROLE_KEY must be configured")
    if _is_placeholder(str(values["SUPABASE_STORAGE_BUCKET"])):
        errors.append("SUPABASE_STORAGE_BUCKET must be configured")

    cors_origins = values["CORS_ORIGINS"]
    if not isinstance(cors_origins, list) or not cors_origins:
        errors.append("CORS_ORIGINS must contain at least one exact production origin")
    else:
        for origin in cors_origins:
            try:
                parsed_origin = urlsplit(str(origin))
                if (
                    parsed_origin.scheme != "https"
                    or not parsed_origin.hostname
                    or "*" in str(origin)
                    or parsed_origin.path
                    or parsed_origin.query
                    or parsed_origin.fragment
                    or parsed_origin.username is not None
                    or parsed_origin.password is not None
                    or _is_local_hostname(parsed_origin.hostname)
                    or _is_placeholder(str(origin))
                ):
                    errors.append("CORS_ORIGINS must contain only exact HTTPS production origins")
                    break
            except ValueError:
                errors.append("CORS_ORIGINS must contain only exact HTTPS production origins")
                break

    jwt_secret = str(values["JWT_SECRET"]).strip()
    if len(jwt_secret) < 32 or _is_placeholder(jwt_secret):
        errors.append("JWT_SECRET must be a configured secret of at least 32 characters")

    selected_key = (
        str(values["GEMINI_API_KEY"])
        if str(values["AI_PROVIDER"]).strip().lower() == "gemini"
        else str(values["OPENAI_API_KEY"])
    )
    if _is_placeholder(selected_key):
        errors.append("The selected AI provider API key must be configured")

    return errors


def _validate_production_config(values: Mapping[str, object]) -> None:
    errors = _production_config_errors(values)
    if errors:
        raise ValueError("Invalid production configuration: " + "; ".join(errors))


APP_ENV = _app_env(os.getenv("APP_ENV", "development"))
APP_NAME = os.getenv("APP_NAME", "InsureGraph AI")
AI_PROVIDER = _ai_provider(os.getenv("AI_PROVIDER", "gemini"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_TIMEOUT_SECONDS = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))
GEMINI_MAX_RETRIES = _positive_int("GEMINI_MAX_RETRIES", 2)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
OPENAI_TIMEOUT_SECONDS = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "30"))
OPENAI_MAX_RETRIES = _positive_int("OPENAI_MAX_RETRIES", 2)
RAG_MAX_CONTEXT_CHARS = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "12000"))
CHAT_MIN_RELEVANCE_SCORE = float(os.getenv("CHAT_MIN_RELEVANCE_SCORE", "0.18"))
MAX_UPLOAD_MB = _positive_int("MAX_UPLOAD_MB", 25)
MAX_UPLOAD_FILES = _positive_int("MAX_UPLOAD_FILES", 10)
MAX_UPLOAD_REQUEST_MB = _positive_int("MAX_UPLOAD_REQUEST_MB", 32)
if not 0 < GEMINI_TIMEOUT_SECONDS <= 300:
    raise ValueError("GEMINI_TIMEOUT_SECONDS must be between 0 and 300.")
if not 0 < OPENAI_TIMEOUT_SECONDS <= 300:
    raise ValueError("OPENAI_TIMEOUT_SECONDS must be between 0 and 300.")
if not GEMINI_MODEL:
    raise ValueError("GEMINI_MODEL must not be empty.")
if not 500 <= RAG_MAX_CONTEXT_CHARS <= 100000:
    raise ValueError("RAG_MAX_CONTEXT_CHARS must be between 500 and 100000.")
if not 0.0 <= CHAT_MIN_RELEVANCE_SCORE <= 1.0:
    raise ValueError("CHAT_MIN_RELEVANCE_SCORE must be between 0 and 1.")
if MAX_UPLOAD_MB < 1:
    raise ValueError("MAX_UPLOAD_MB must be at least 1.")
if not 1 <= MAX_UPLOAD_FILES <= 50:
    raise ValueError("MAX_UPLOAD_FILES must be between 1 and 50.")
if MAX_UPLOAD_REQUEST_MB <= MAX_UPLOAD_MB:
    raise ValueError("MAX_UPLOAD_REQUEST_MB must be greater than MAX_UPLOAD_MB.")
if GEMINI_MAX_RETRIES > 5:
    raise ValueError("GEMINI_MAX_RETRIES must not exceed 5.")
if OPENAI_MAX_RETRIES > 5:
    raise ValueError("OPENAI_MAX_RETRIES must not exceed 5.")
DATABASE_URL = _database_url(os.getenv("DATABASE_URL", "sqlite:///./insuregraph.db").strip())
PGSSLMODE = _database_tls_setting(
    DATABASE_URL, "sslmode", os.getenv("PGSSLMODE", "")
)
PGSSLROOTCERT = _database_tls_setting(
    DATABASE_URL, "sslrootcert", os.getenv("PGSSLROOTCERT", "")
)
DATABASE_AUTO_CREATE = _boolean("DATABASE_AUTO_CREATE", "true")
AUTH_ENABLED = _boolean("AUTH_ENABLED", "true")
JWT_SECRET = os.getenv("JWT_SECRET", "").strip()
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
if JWT_ALGORITHM not in {"HS256", "HS384", "HS512"}:
    raise ValueError("JWT_ALGORITHM must be one of HS256, HS384, or HS512.")
JWT_EXPIRE_MINUTES = _positive_int("JWT_EXPIRE_MINUTES", 60)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CELERY_ENABLED = _boolean("CELERY_ENABLED", "false")
ASYNC_PROCESSING_THRESHOLD_MB = _positive_int("ASYNC_PROCESSING_THRESHOLD_MB", 5)
RATE_LIMIT_PER_MINUTE = _positive_int("RATE_LIMIT_PER_MINUTE", 120)
CORS_ORIGINS = _cors_origins(os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,"
    "http://localhost:5174,http://127.0.0.1:5174,"
    "http://localhost:5175,http://127.0.0.1:5175"
))
USE_SENTENCE_TRANSFORMERS = _boolean("USE_SENTENCE_TRANSFORMERS", "false")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "")
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))

# Document storage
STORAGE_BACKEND = os.getenv("STORAGE_BACKEND", "local").strip().lower()
SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
SUPABASE_STORAGE_BUCKET = os.getenv("SUPABASE_STORAGE_BUCKET", "documents").strip()

if STORAGE_BACKEND not in {"local", "supabase"}:
    raise ValueError("STORAGE_BACKEND must be 'local' or 'supabase'.")

if STORAGE_BACKEND == "supabase" and not all(
    [SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, SUPABASE_STORAGE_BUCKET]
):
    raise ValueError("Supabase storage requires SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY and SUPABASE_STORAGE_BUCKET.")

if APP_ENV == "production":
    _validate_production_config({
        "DATABASE_URL": DATABASE_URL,
        "DATABASE_AUTO_CREATE": DATABASE_AUTO_CREATE,
        "PGSSLMODE": PGSSLMODE,
        "PGSSLROOTCERT": PGSSLROOTCERT,
        "AUTH_ENABLED": AUTH_ENABLED,
        "JWT_SECRET": JWT_SECRET,
        "REDIS_URL": REDIS_URL,
        "CELERY_ENABLED": CELERY_ENABLED,
        "STORAGE_BACKEND": STORAGE_BACKEND,
        "SUPABASE_URL": SUPABASE_URL,
        "SUPABASE_SERVICE_ROLE_KEY": SUPABASE_SERVICE_ROLE_KEY,
        "SUPABASE_STORAGE_BUCKET": SUPABASE_STORAGE_BUCKET,
        "CORS_ORIGINS": CORS_ORIGINS,
        "AI_PROVIDER": AI_PROVIDER,
        "GEMINI_API_KEY": GEMINI_API_KEY,
        "OPENAI_API_KEY": OPENAI_API_KEY,
    })
