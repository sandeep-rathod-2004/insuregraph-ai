# Environment Setup

Copy `backend/.env.example` to `backend/.env`; keep the latter out of version control. Authentication is enabled by default, so provide a randomly generated `JWT_SECRET` of at least 32 characters. Provider API keys are optional for offline/local fallback behavior.

| Variable | Purpose |
|---|---|
| `AI_PROVIDER` | Select `gemini` (default) or `openai`; other values fail at startup |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Gemini Developer API credential and model; default model is `gemini-3.5-flash-lite` |
| `GEMINI_TIMEOUT_SECONDS`, `GEMINI_MAX_RETRIES` | Gemini request timeout and bounded retry count |
| `CHAT_MIN_RELEVANCE_SCORE` | Minimum retrieval relevance for treating a chat result as document evidence (0–1; default `0.18`) |
| `DATABASE_URL` | SQLAlchemy URL; PostgreSQL uses `postgresql+psycopg://...`, local default is SQLite |
| `DATABASE_AUTO_CREATE` | Development-only SQLite schema creation; use Alembic for PostgreSQL |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | Backend provider secret and model |
| `OPENAI_TIMEOUT_SECONDS`, `OPENAI_MAX_RETRIES` | Bounded provider timeout and retry count |
| `AUTH_ENABLED`, `JWT_SECRET`, `JWT_EXPIRE_MINUTES` | Enable bearer auth and token signing |
| `MAX_UPLOAD_MB` | Per-file upload bound |
| `DATA_DIR` | Private retained source files for retry, deleted with the document |
| `CELERY_ENABLED`, `REDIS_URL` | Optional Redis broker/result backend and background task processing |
| `ASYNC_PROCESSING_THRESHOLD_MB` | Queue threshold for background uploads |
| `RATE_LIMIT_PER_MINUTE` | Per-process API request limit; uploads are additionally capped |
| `CORS_ORIGINS` | Comma-separated explicit allowed frontend origins |
| `USE_SENTENCE_TRANSFORMERS` | Optional dense local embedding backend; missing chunk vectors are encoded from durable PostgreSQL text at query time |
| `CHROMA_PERSIST_DIR` | Optional persistent Chroma directory; production deployments need a persistent mounted volume for vectors to survive restarts |

With the documented defaults (`USE_SENTENCE_TRANSFORMERS=false` and no
`CHROMA_PERSIST_DIR`), chat retrieval uses TF-IDF over the authenticated
PostgreSQL chunks. Chroma is optional; a missing or empty Chroma result falls
back to those database chunks.
| `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` | Optional Neo4j integration settings |

The configured Gemini model `gemini-2.5-flash` is deprecated and automatically routes to `gemini-3.5-flash-lite` as of December 1, 2026; prefer setting the replacement directly. Google documents the [model and structured-output capabilities](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite) and the [deprecation schedule](https://ai.google.dev/gemini-api/docs/deprecations).

Use long randomly generated JWT secrets and database passwords. Store production credentials in a secret manager, use TLS for external database/Redis connections, and never expose provider keys to the browser. The app does not encrypt source documents or extracted text at rest.
