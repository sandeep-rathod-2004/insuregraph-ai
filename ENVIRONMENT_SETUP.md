# Environment Setup

Copy `backend/.env.example` to `backend/.env`; keep the latter out of version control. No secret is needed for local SQLite/demo mode.

| Variable | Purpose |
|---|---|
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
| `USE_SENTENCE_TRANSFORMERS` | Optional dense local embedding backend |
| `CHROMA_PERSIST_DIR` | Optional persistent Chroma directory |
| `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` | Optional Neo4j integration settings |

Use long randomly generated JWT secrets and database passwords. Store production credentials in a secret manager, use TLS for external database/Redis connections, and never expose provider keys to the browser. The app does not encrypt source documents or extracted text at rest.
