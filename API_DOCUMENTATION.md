# API Documentation

Base URL: `http://localhost:8000`. Interactive OpenAPI docs: `/docs`.

When `AUTH_ENABLED=true`, routes using the authenticated-user dependency—including provider status and validation—require a bearer token. Health and auth registration/login are public. Each protected query is scoped to the authenticated user.

## Health and provider
- `GET /api/health` — database, document/chunk/graph counts, and auth configuration status.
- `GET /api/llm/status` — selected provider, model, configuration state, token-use totals, and `auth_required`; never includes key contents.
- `POST /api/llm/validate` — explicit network check for configured model access.

Set `AI_PROVIDER=gemini` (default) or `AI_PROVIDER=openai` in the backend
environment. Gemini reads `GEMINI_API_KEY` and `GEMINI_MODEL`; OpenAI reads
`OPENAI_API_KEY` and `OPENAI_MODEL`. Provider errors use stable `code` values
such as `invalid_credentials`, `model_unavailable`, `quota_exhausted`,
`rate_limited`, `provider_timeout`, and `invalid_structured_output`.

## Authentication
- `POST /api/auth/register` with `{"email":"user@example.com","password":"at-least-12-characters"}`
- `POST /api/auth/login` with the same fields.

Use `Authorization: Bearer <access_token>` on protected requests.

## Documents
- `POST /api/documents/upload` — multipart `files` (repeat per file), optional `password` for encrypted PDFs.
- `GET /api/documents`
- `GET /api/documents/{id}`
- `GET /api/documents/{id}/preview`
- `POST /api/documents/{id}/extract` — structured LLM extraction if configured, otherwise explicit heuristic output.
- `POST /api/documents/{id}/retry` — retry a retained failed source; optional PDF `password`.
- `DELETE /api/documents/{id}` — deletes relational chunks, graph references, source file, and vectors when available.

Upload results are independent per file. A failure includes `error.error_code`, `error.error_type`, `error.error_message`, and `error.suggested_action`. Large files can return `QUEUED`; check document status/progress.

## Chat and retrieval

`POST /api/chat`

```json
{"question":"What is the stated deadline?","top_k":5,"answer_mode":"auto","document_ids":["optional-id"]}
```

Chat questions are limited to 4,000 characters, and `document_ids` accepts at
most 100 entries per request.

`answer_mode` may be `auto` (default), `documents`, or `general`. Auto routes clearly document-specific questions to retrieval and other questions to general AI. Document answers include `answer_type: "document_grounded"` and source IDs; general answers include `answer_type: "general_ai"` and the label “General AI — not verified against uploaded documents.” Document-only questions without sufficiently relevant evidence return `answer_type: "insufficient_context"` without citations. `CHAT_MIN_RELEVANCE_SCORE` sets the chat retrieval floor (default `0.18`).

Response includes `answer`, `answer_type`, `answer_label`, `generation_mode`, and ranked `sources` with source ID (`S1`), filename, chunk index, snippet, and score. General and insufficient-context responses have no document sources. `GET /api/chat/history` returns persisted history; conversation messages retain compatible generation modes and derive the answer type for older records.

Conversation management is available through `GET` and `POST
/api/chat/conversations`, `GET /api/chat/conversations/{id}/messages`, and
`PATCH`/`DELETE /api/chat/conversations/{id}`. The owner-scoped conversation
list includes a `message_count` and a `preview` containing the latest saved
question (up to 240 characters). Message content and previews are returned only
for conversations owned by the authenticated user.

Gemini answers with invalid or missing citations receive at most one repair
request using the same evidence and source IDs; the repaired answer is validated
again. Factual paragraphs, individual nested or numbered list items, and table
data rows require their own ending citation. If validation still fails, the API
returns a structured `503` with safe diagnostics (`source_count`,
found/unknown citation IDs, uncited-line count and line/block positions, and
empty-response status). Generated answers and document text are not included
in those diagnostics.

When a question names an uploaded filename, retrieval first scopes to matching
documents owned by the authenticated user. A summary request for a named file
uses its chunks within the bounded context budget; other document questions use
hybrid vector/dense and TF-IDF retrieval. The relevance floor applies to ranked
retrieval scores and is not lowered for summaries. Chroma misses fall back to
the durable PostgreSQL chunks.

## Knowledge graph
- `GET /api/graph`
- `POST /api/graph/query` with `{"entity":"Acme","depth":3,"algorithm":"bfs"}` for BFS/DFS.
- Include `"target":"Other entity"` to return a shortest path.

Co-occurrence edges are labeled `inferred`; explicit fact relationships carry
`provenance`, `document_id`, a quoted `evidence_text`, and source character
offsets. Graph queries are useful for tracing source support, not for treating
co-occurrence as an asserted fact.

## Evaluation
- `POST /api/evaluation/run` accepts a versioned dataset envelope:

```json
{
  "dataset_id": "insurance-core",
  "version": "1.0.0",
  "schema_version": 1,
  "chunks": [],
  "examples": [{"question": "What is the stated deadline?"}]
}
```

- The previous flat run request (`dataset`, `dataset_version`, and optional
  `chunks`) remains supported and is normalized through the same dataset
validation. When flat requests omit `chunks`, relevance references are
checked against the current owner's stored chunks.
- `POST /api/evaluation/run-golden` to evaluate saved examples.
- `GET /api/evaluation/golden`, `POST /api/evaluation/golden`, `DELETE /api/evaluation/golden/{id}`
- `POST /api/evaluation/datasets` creates a first-class dataset.
- `GET /api/evaluation/datasets` lists owner-scoped datasets.
- `GET /api/evaluation/datasets/{dataset_id}` reads a dataset and its versions.
- `PATCH /api/evaluation/datasets/{dataset_id}` renames a dataset.
- `DELETE /api/evaluation/datasets/{dataset_id}` deletes a dataset and its versions.
- `POST /api/evaluation/datasets/{dataset_id}/versions` creates a draft version
  from owner-scoped `chunk_ids` and shared `EvaluationExample` objects.
- `GET /api/evaluation/datasets/{dataset_id}/versions` lists versions.
- `GET /api/evaluation/datasets/{dataset_id}/versions/{version}` reads one version.
- `POST /api/evaluation/datasets/{dataset_id}/versions/{version}/publish`
  protects a version from example changes.
- `DELETE /api/evaluation/datasets/{dataset_id}/versions/{version}` deletes a
  draft version only.
- `POST /api/evaluation/datasets/{dataset_id}/versions/{version}/examples`
  creates an example in a draft version.
- `PATCH /api/evaluation/datasets/{dataset_id}/versions/{version}/examples/{id}`
  replaces an example in a draft version.
- `DELETE /api/evaluation/datasets/{dataset_id}/versions/{version}/examples/{id}`
  deletes an example from a draft version.
- `POST /api/evaluation/datasets/{dataset_id}/versions/{version}/run` evaluates
  only the selected version and its associated corpus.
- `GET /api/evaluation/metrics`, `GET /api/evaluation/history`
- `POST /api/evaluation/human` and `GET /api/evaluation/human`
- `POST /api/evaluation/judge` returns an advisory judge result or an explicit unavailable status.
- `GET /api/settings` returns the authenticated account email and validated
  chat preferences.
- `PATCH /api/settings` updates the account email and preferences.
- `GET /api/workflow/history` returns the newest 50 owner-scoped workflow runs.

Provider-backed answer generation, structured extraction, and judging are
disabled by default for evaluation API requests. To opt in for a single
`POST /api/evaluation/run`, `POST /api/evaluation/run-golden`,
`POST /api/evaluation/datasets/{dataset_id}/versions/{version}/run`, or
`POST /api/evaluation/judge` request, send
`X-Evaluation-Provider-Opt-In: true`. The header accepts only `true` or `false`;
omitting it is equivalent to `false`. With no opt-in, runs use local processing
and report provider-dependent stages as skipped or not run. The CLI remains
offline by default and requires `--allow-provider` to enable provider calls.

The versioned envelope requires a dataset ID, version, integer `schema_version`
of `1`, and 1–100 examples. It allows up to 500 chunks, including an empty
chunk list when examples have no relevance references. Chunk IDs must be unique;
relevant chunk and document IDs must identify chunks/documents in the envelope.
The raw `POST /api/evaluation/run` body is limited to 16 MiB while streaming,
and the normalized dataset has a separate 16 MiB serialized-size limit. A
chunk's optional `owner_id` is ignored; ownership is never selected by request
data. The CLI loader uses this same versioned schema and validation.

Example evaluation item:

```json
{
  "question":"What is the stated deadline?",
  "expected_answer":"September 1",
  "expected_keywords":["September", "1"],
  "expected_entities":["September 1"],
  "expected_extracted_entities":[{"name":"CLM-12345","type":"CLAIM"}],
  "expected_relationships":[{"source":"CLM-12345","relation":"LINKED_TO","target":"POL-12345"}],
  "relevant_document_ids":["document-uuid"],
  "relevant_chunk_ids":["chunk-uuid"],
  "top_k":5
}
```

The response separates exact keyword/entity matching, extraction entity and
relationship metrics, retrieval Precision@K/Recall@K/MRR, exact match, optional
embedding cosine similarity, advisory LLM-judge scores, and heuristic token
overlap. Retrieval labels may be chunk IDs or document IDs. An unavailable or
unlabeled metric is null/status-marked; token overlap is not semantic
correctness. See [EVALUATION_METHODOLOGY.md](./EVALUATION_METHODOLOGY.md) for
definitions and the versioned sample dataset.

## Workflow
- `POST /api/workflow/run` with `{"question":"Summarize the findings","top_k":5}`
- `GET /api/workflow/history`

Workflow result/traces are persisted. Current stages are retrieval, answer generation, and advisory judging; this is not represented as a LangGraph multi-agent system.
