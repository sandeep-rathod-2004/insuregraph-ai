# Testing

## Backend regression and deterministic evaluation

From `backend`:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q app migrations
.\.venv\Scripts\python.exe -m app.evaluation --dataset data\samples\golden_dataset.json
```

Tests cover ingestion/chunking, graph algorithms and provenance, retrieval
filters and citations, structured-output validation and bounded correction,
provider authentication/rate-limit/timeout handling, extraction evidence and
duplicate/hallucinated fact rejection, evaluation metrics, SQLite persistence,
tenant isolation, uploads, processing-job outbox/recovery/idempotency, and
document-to-chat/workflow integration. Routine backend database tests use
SQLite. Gemini provider tests mock the Google SDK and cover provider selection,
Pydantic JSON output, auth/quota/rate-limit/timeout errors, retry limits, token
usage, grounded RAG citations, and evidence-checked extraction. The test
configuration prevents normal tests from calling either provider even when API
keys exist in the developer environment.

## Live worker crash recovery

The worker-crash integration test is opt-in and requires isolated, disposable
PostgreSQL and Redis instances with the Alembic schema applied. Configure
`DATABASE_URL` and `REDIS_URL` outside source files, then run:

```powershell
$env:INSUREGRAPH_RUN_CRASH_RECOVERY_TESTS = "true"
.\.venv\Scripts\python.exe -m pytest -q tests\test_worker_crash_integration.py
```

It submits a real Celery task, terminates the active worker, starts a
replacement, and waits for database lease recovery. It does not manually
restore Kombu messages. Do not run against production services.

## Live Gemini integration

Live Gemini requests are opt-in and are not part of the normal test suite. Set
`GEMINI_API_KEY` securely in the backend process environment and explicitly
enable:

```powershell
$env:INSUREGRAPH_RUN_LIVE_GEMINI_TESTS = "true"
.\.venv\Scripts\python.exe -m pytest -q tests\test_gemini_live.py
```

The tests validate credentials, make real structured extraction and RAG
requests, verify citation/evidence checks, and assert returned token usage.
Without the opt-in flag, tests are skipped; mocked tests are not live
verification. Do not commit credentials.

## Live OpenAI integration

Set `OPENAI_API_KEY` securely in the backend process environment, then opt in:

```powershell
$env:INSUREGRAPH_RUN_LIVE_LLM_TESTS = "true"
.\.venv\Scripts\python.exe -m pytest -q tests\test_openai_live.py
```

The tests verify configured credentials, structured extraction, cited RAG,
insufficient context, provider failure, advisory judging, and token usage.
Set `AI_PROVIDER=openai` for the application provider and configure
`OPENAI_API_KEY`. Without an already configured and valid key, these tests are
skipped and live integration is **NOT VERIFIED**. Unit tests use fake clients
and are not live provider verification. Never store credentials in source
files or test fixtures.

## Frontend, TypeScript, and production bundle

From `frontend`:

```powershell
npm test
npm run build
```

`npm test` invokes the configured `vitest run` script. The production build
includes the TypeScript compiler check before Vite builds the bundle.

## Migration checks

Set `DATABASE_URL` to a development or disposable database, then from
`backend`:

```powershell
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\alembic.exe check
```

Never use a production database for tests or migration experiments.
