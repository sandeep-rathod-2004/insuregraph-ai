import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _positive_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value < 0:
        raise ValueError(f"{name} must not be negative.")
    return value


APP_NAME = os.getenv("APP_NAME", "InsureGraph AI")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
OPENAI_TIMEOUT_SECONDS = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "30"))
OPENAI_MAX_RETRIES = _positive_int("OPENAI_MAX_RETRIES", 2)
RAG_MAX_CONTEXT_CHARS = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "12000"))
MAX_UPLOAD_MB = _positive_int("MAX_UPLOAD_MB", 25)
if not 0 < OPENAI_TIMEOUT_SECONDS <= 300:
    raise ValueError("OPENAI_TIMEOUT_SECONDS must be between 0 and 300.")
if not 500 <= RAG_MAX_CONTEXT_CHARS <= 100000:
    raise ValueError("RAG_MAX_CONTEXT_CHARS must be between 500 and 100000.")
if MAX_UPLOAD_MB < 1:
    raise ValueError("MAX_UPLOAD_MB must be at least 1.")
if OPENAI_MAX_RETRIES > 5:
    raise ValueError("OPENAI_MAX_RETRIES must not exceed 5.")
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./insuregraph.db")
DATABASE_AUTO_CREATE = os.getenv("DATABASE_AUTO_CREATE", "true").lower() == "true"
AUTH_ENABLED = os.getenv("AUTH_ENABLED", "true").lower() == "true"
JWT_SECRET = os.getenv("JWT_SECRET", "").strip()
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
if JWT_ALGORITHM not in {"HS256", "HS384", "HS512"}:
    raise ValueError("JWT_ALGORITHM must be one of HS256, HS384, or HS512.")
JWT_EXPIRE_MINUTES = _positive_int("JWT_EXPIRE_MINUTES", 60)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CELERY_ENABLED = os.getenv("CELERY_ENABLED", "false").lower() == "true"
ASYNC_PROCESSING_THRESHOLD_MB = _positive_int("ASYNC_PROCESSING_THRESHOLD_MB", 5)
RATE_LIMIT_PER_MINUTE = _positive_int("RATE_LIMIT_PER_MINUTE", 120)
CORS_ORIGINS = [origin.strip() for origin in os.getenv(
    "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(",") if origin.strip()]
USE_SENTENCE_TRANSFORMERS = os.getenv("USE_SENTENCE_TRANSFORMERS", "false").lower() == "true"
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "")
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
