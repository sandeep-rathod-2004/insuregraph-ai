# InsureGraph AI

InsureGraph AI is a local-first document intelligence and LLM evaluation application. The bright React/Vite workspace connects to a FastAPI backend for ingestion, retrieval, knowledge graphs, chat, and evaluation.

## Problem statement

Insurance policy and claims information is spread across long documents. InsureGraph demonstrates a local workflow for turning uploaded files into searchable, source-linked facts and relationships, answering questions against retrieved evidence, and measuring extraction/retrieval behavior against labeled examples. It is an engineering portfolio project, not an insurance decision or production claims system.

## Technology stack

- Python 3.12, FastAPI, Pydantic, SQLAlchemy, Alembic
- PostgreSQL or SQLite; optional Celery workers with Redis
- React, TypeScript, Vite, Vitest
- NetworkX for graph operations; optional Chroma and Sentence Transformers
- Google GenAI SDK with Gemini as the default provider; optional OpenAI API for structured extraction, cited answers, and advisory judging

## Current capabilities

- Per-file document status, structured parser errors, password-protected PDF support, OCR paths, size limits, and retained source files for retries.
- Durable SQLAlchemy records for documents, chunks, users, chat, evaluations, golden examples, human ratings, workflow runs, and graph data.
- Alembic schema migration support for PostgreSQL and SQLite.
- Optional Celery/Redis processing for larger files, with PostgreSQL-backed job states, leases, stale-job recovery, outbox dispatch, and retryable source files.
- TF-IDF retrieval with optional Chroma and Sentence Transformers. Retrieval results are scoped by document IDs and authenticated owner.
- Gemini by default and OpenAI by explicit selection for structured extraction, cited answer generation, and advisory judging. Both providers use bounded retries, Pydantic validation, token-use accounting, and evidence checks.
- JWT bearer authentication, per-user document access, and an in-process request limiter.
- NetworkX graph traversal (BFS, DFS, shortest paths), with evidence references and extracted/inferred relationship labels.
- Versioned golden datasets; separate extraction and retrieval metrics, exact matching, optional embedding similarity, advisory LLM judging, and separately stored human ratings.

## Local setup

Use Python 3.12 and Node.js 20+. For a simple local setup, use SQLite and keep authentication enabled:

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

In `backend/.env`, set:

```dotenv
AI_PROVIDER=gemini
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TIMEOUT_SECONDS=30
GEMINI_MAX_RETRIES=2
DATABASE_URL=sqlite:///./insuregraph.db
DATABASE_AUTO_CREATE=true
AUTH_ENABLED=true
JWT_SECRET=<random secret of at least 32 characters>
CELERY_ENABLED=false
```

Generate a secret locally with `python -c "import secrets; print(secrets.token_urlsafe(48))"` and place it in `backend/.env`; do not commit it. The API refuses to start when authentication is enabled without a sufficiently long secret.

Set `GEMINI_API_KEY` in `backend/.env` for Gemini. If using OpenAI, set `AI_PROVIDER=openai` and configure `OPENAI_API_KEY` and `OPENAI_MODEL`. Keep provider keys server-side and never commit them.

Start the API:

```powershell
uvicorn app.main:app --reload
```

In another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`; API docs are at `http://localhost:8000/docs`.

## PostgreSQL and background workers

Set `DATABASE_URL` to a PostgreSQL SQLAlchemy URL and apply schema migrations before starting the API:

```powershell
cd backend
alembic upgrade head
```

For Redis/Celery, configure `REDIS_URL`, set `CELERY_ENABLED=true`, then run:

```powershell
celery -A app.celery_app.celery_app worker --loglevel=INFO --pool=solo
```

Uploads at or above `ASYNC_PROCESSING_THRESHOLD_MB` are queued. Their status and progress are available from the document endpoints.

## Authentication

Authentication is enabled by default. Provide a randomly generated `JWT_SECRET` of at least 32 characters, register a user via `POST /api/auth/register`, and send the returned bearer token on protected API requests. The web app stores the token for the current browser session only. To run an unauthenticated local demo, explicitly set `AUTH_ENABLED=false`; never expose that mode to a network. The Compose API port is bound to loopback by default.

The Compose Neo4j ports are bound to loopback. Before starting the Compose stack,
set `NEO4J_PASSWORD` in the project `.env` or shell environment to an operator-
provided password accepted by Neo4j; there is no committed default credential.
The optional graph mirror also requires matching `NEO4J_URI`, `NEO4J_USER`, and
`NEO4J_PASSWORD` values in `backend/.env`.

## AI providers

Gemini is selected by default (`AI_PROVIDER=gemini`). Set `GEMINI_API_KEY` and optionally `GEMINI_MODEL`, `GEMINI_TIMEOUT_SECONDS`, and `GEMINI_MAX_RETRIES`. Google currently documents `gemini-3.5-flash-lite` as a stable model with structured-output support. The previously configured `gemini-2.5-flash` is deprecated and, as of December 1, 2026, requests are routed to `gemini-3.5-flash-lite`; update the model setting to avoid relying on that compatibility routing. See Google's [Gemini 3.5 Flash-Lite model details](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite), [structured output guide](https://ai.google.dev/gemini-api/docs/structured-output), and [deprecation schedule](https://ai.google.dev/gemini-api/docs/deprecations).

To use OpenAI, set `AI_PROVIDER=openai` and configure `OPENAI_API_KEY` and `OPENAI_MODEL`. `GET /api/llm/status` reports the selected provider and token usage without returning credentials; `POST /api/llm/validate` explicitly checks model access. Chat distinguishes cited document-grounded answers, general AI answers, and insufficient document evidence. Provider failures and invalid citations return structured errors; chat does not present local excerpts as generated answers. Extraction marks heuristic fallback and provider errors in metadata.

Live integration tests are opt-in and separate for Gemini and OpenAI; see [TESTING.md](./TESTING.md). Do not commit credentials. Live integration is NOT VERIFIED unless tests have run successfully against a real configured provider.

## Reproducible evaluation

The versioned synthetic fixture includes labeled insurance entities, relationships, and relevant chunks. Run it offline from `backend`:

```powershell
.\.venv\Scripts\python.exe -m app.evaluation --dataset data\samples\golden_dataset.json
```

By default this uses deterministic local extraction/answer fallback and does not call an AI provider. To explicitly permit configured provider calls, add `--allow-provider`. See [EVALUATION_METHODOLOGY.md](./EVALUATION_METHODOLOGY.md) for formulas and interpretation; heuristic overlap is not semantic correctness.

## Tests

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -q
cd ..\frontend
npm test
npm run build
```

See [TESTING.md](./TESTING.md), [ENVIRONMENT_SETUP.md](./ENVIRONMENT_SETUP.md), [DEPLOYMENT.md](./DEPLOYMENT.md), [API_DOCUMENTATION.md](./API_DOCUMENTATION.md), and [ARCHITECTURE.md](./ARCHITECTURE.md).

## Demo walkthrough

Run the API and frontend using the local setup above. In the Documents tab,
upload a **synthetic, non-sensitive** text file containing a policy number,
insured party, coverage, deductible, and claim. Then:

1. Ask the AI Assistant a question answerable from that document and inspect the retrieved source chunks and generation mode.
2. Search the Knowledge Graph for a policy or claim ID; distinguish source-extracted relationships from inferred co-occurrence.
3. Open Evaluation and run a versioned labeled dataset. Inspect retrieval rankings, extraction evidence, metric methods, and unavailable/skipped statuses.
4. For repeatable offline evaluation without starting the UI, run the CLI command above.

No application screenshots are included in this workspace. Capture screenshots
from your local synthetic-data demo before adding portfolio images; do not use
customer documents or imply that mock/live-unverified results came from a
production service.

## Verification status

Latest local run: backend **64 passed, 9 skipped**; frontend **5 passed**;
TypeScript/production build and Python compilation passed. Alembic
`upgrade head`/`check` passed against a disposable SQLite database. The nine
skips were six opt-in OpenAI tests, two opt-in Gemini tests, and one live
PostgreSQL/Redis worker-crash test. A Gemini key is configured, but
`INSUREGRAPH_RUN_LIVE_GEMINI_TESTS` is disabled; **no live Gemini request was
performed**, and live Gemini integration remains **NOT VERIFIED**. The local
`GEMINI_MODEL=gemini-2.5-flash` setting is deprecated; Google currently
auto-routes it to `gemini-3.5-flash-lite`. PostgreSQL migration behavior and
live crash recovery were not verified in this phase.

## Current limitations

- The default Docker Compose file does not provision PostgreSQL or Redis; configure dedicated services and apply migrations for a durable deployment.
- The stored original file and extracted text are not application-encrypted at rest. Use encrypted storage/volumes and appropriate database access controls before handling sensitive content.
- Authentication currently provides accounts and tenant ownership but not roles, email verification, password recovery, or MFA.
- Rate limiting is process-local and not shared across multiple workers or replicas.
- Chroma deletion can fail during an outage; the API reports `vectors_deleted=false` and retrieval continues to filter against durable chunk rows.
- Faithfulness and relevance token overlaps are heuristic diagnostics. Embedding similarity and LLM-judge scores are not proof of grounded correctness; validated human review remains necessary.
- OCR depends on a working Tesseract installation. Legacy DOC/PPT/XLS binary files are rejected.
- LangGraph, Neo4j, object storage, malware scanning, and production-grade observability are not implemented as active services.

Never commit `.env` files or upload sensitive documents to an untrusted deployment.
