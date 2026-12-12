# Architecture

```text
React + TypeScript UI
       | HTTP (optional bearer token)
       v
FastAPI
  |-- document parsing / chunking ------> private source files
  |                                      |
  |                                      v
  |-- SQLAlchemy <---- PostgreSQL or SQLite
  |     |-- documents, chunks, jobs, chat, evals, graph
  |     |
  |     +-- processing-job outbox state --> Celery --> Redis broker
  |                                             |
  |                                             v
  |                                      worker claim + lease
  |                                      heartbeat + recovery
  |                                             |
  |                                             +--> idempotent document processor
  |                                                  chunks + graph facts/edges
  |
  |-- RAG: owner-scoped chunks --> Chroma (optional) / TF-IDF
  |                                  |
  |                                  v
  |                     context budget + citation validator
  |                                  |
  |                    Gemini (default) / OpenAI (optional) / evidence excerpts
  |
  +-- evaluation: versioned labels + corpus
        |-- exact/extraction/retrieval metrics
        |-- optional embedding similarity / advisory judge
        +-- persisted run; human ratings stored separately
```

## Data flow

1. A client submits a file to FastAPI. The ingestion path parses supported file
   types, creates text chunks and stores document state; large-file processing
   can be queued instead of performed in the request.
2. Async submissions persist a `ProcessingJob` before dispatch. The dispatcher
   publishes the job ID to Celery/Redis. A worker claims the job with a lease,
   renews its heartbeat, and writes chunk and graph state idempotently. Worker
   startup and periodic recovery inspect stale leases and retry within the
   configured attempt limit.
3. Chat retrieval selects only the caller's permitted persisted chunks, ranks
   candidates, and applies the configured context limit. When configured, the
   provider answers against that evidence; citation validation rejects unknown
   labels or unsupported answer lines. Without a provider or valid citations,
   the response is explicitly labeled as evidence excerpts/fallback.
4. Evaluation consumes a versioned set of examples and optional fixture chunks,
   calculates only metrics with their required labels/models, and records
   status/method metadata. Human ratings remain separate from automatic
   aggregates.

## Source boundaries

- `app/main.py` wires endpoints, ownership checks, request limits, and status responses.
- `app/config.py` reads environment configuration; secrets are never returned by configuration endpoints.
- `app/database.py` creates the SQLAlchemy engine/session dependency.
- `app/db_models.py` declares persistent ORM tables. `migrations/versions/` is the Alembic history.
- `app/document_service.py` extracts/chunks/indexes documents and saves status/progress.
- `app/tasks.py` implements optional Celery processing; the worker reads source data from the configured data directory, not task arguments.
- `app/providers.py` implements the shared Gemini/OpenAI provider interface, bounded retries, timeouts, credential errors, structured JSON outputs, and keyless status.
- `app/retrieval.py` searches only the chunk set selected by ownership and metadata filters.
- `app/knowledge_graph.py` performs insurance-focused rule extraction and graph operations; asserted relationships are evidence-backed and co-occurrence is explicitly inferred.
- `app/evaluation.py` calculates separate keyword, entity, relationship, retrieval, exact-match, optional embedding, judge, and heuristic metrics against a versioned golden dataset.

## Persistence and local mode

PostgreSQL is configured with `DATABASE_URL` and schema changes are applied using Alembic. SQLite is the local demo default when no URL is supplied; its schema can be created automatically for development. Document content and chunks are currently persisted in the configured relational database; original source bytes are retained under `DATA_DIR` until document deletion to support processing retry.

Chroma is optional; relational chunks remain authoritative. If vector deletion is unavailable, the API reports that condition and excludes deleted chunks from subsequent retrieval using database filters. NetworkX graph state is restored from persisted node/edge records on startup; user-facing graph queries are rebuilt from the caller's owned completed documents.

## Security boundaries

Auth is opt-in with `AUTH_ENABLED=true`, `JWT_SECRET`, PBKDF2 password hashes, JWT bearer tokens, and per-owner document/chat/evaluation queries. Rate limiting is in-process; deploy a shared gateway/distributed limiter for multiple API workers. No at-rest document encryption, malware scanning, role model, or MFA is supplied.

## Quality and AI behavior

Gemini and OpenAI model responses must cite backend-issued `[S#]` labels and each answer line must be supported by verbatim evidence. Unsupported statements and unknown citations are rejected in favor of clearly marked evidence excerpts. Structured facts and explicit relationships carry source evidence; duplicate facts are removed. Missing API keys never produce a generated-looking answer.

Keyword/entity/retrieval measurements require labels; lexical faithfulness/relevance fields are explicitly called heuristics. Embedding similarity is optional, LLM-judge ratings are advisory, and human ratings remain separate from automatic metrics.

## Known gaps

Redis/Celery, PostgreSQL, Gemini/OpenAI, Chroma, and Neo4j require operator-provided services/credentials. This repository does not run a real multi-agent LangGraph orchestration, provide object storage, or claim production readiness without deployment-level encryption, monitoring, rate limits, and retention controls.
