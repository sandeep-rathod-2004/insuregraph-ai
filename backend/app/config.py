import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _positive_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value < 0:
        raise ValueError(f"{name} must not be negative.")
    return value


def _ai_provider(value: str) -> str:
    provider = value.strip().lower()
    if provider not in {"gemini", "openai"}:
        raise ValueError("AI_PROVIDER must be either 'gemini' or 'openai'.")
    return provider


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
MAX_UPLOAD_MB = _positive_int("MAX_UPLOAD_MB", 25)
MAX_UPLOAD_FILES = _positive_int("MAX_UPLOAD_FILES", 10)
if not 0 < GEMINI_TIMEOUT_SECONDS <= 300:
    raise ValueError("GEMINI_TIMEOUT_SECONDS must be between 0 and 300.")
if not 0 < OPENAI_TIMEOUT_SECONDS <= 300:
    raise ValueError("OPENAI_TIMEOUT_SECONDS must be between 0 and 300.")
if not GEMINI_MODEL:
    raise ValueError("GEMINI_MODEL must not be empty.")
if not 500 <= RAG_MAX_CONTEXT_CHARS <= 100000:
    raise ValueError("RAG_MAX_CONTEXT_CHARS must be between 500 and 100000.")
if MAX_UPLOAD_MB < 1:
    raise ValueError("MAX_UPLOAD_MB must be at least 1.")
if not 1 <= MAX_UPLOAD_FILES <= 50:
    raise ValueError("MAX_UPLOAD_FILES must be between 1 and 50.")
if GEMINI_MAX_RETRIES > 5:
    raise ValueError("GEMINI_MAX_RETRIES must not exceed 5.")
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
