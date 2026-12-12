# Deployment configuration

InsureGraph AI is a portfolio demonstrator. The Compose file is for trusted
local development and is not a production deployment manifest.

## Provider selection

`AI_PROVIDER` accepts only `gemini` or `openai` and defaults to `gemini`.
Configure only the selected provider's key in the backend environment:

```dotenv
AI_PROVIDER=gemini
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TIMEOUT_SECONDS=30
GEMINI_MAX_RETRIES=2
```

For OpenAI, set `AI_PROVIDER=openai`, then configure `OPENAI_API_KEY` and
`OPENAI_MODEL`. Keys must remain server-side; never put them in frontend
variables, images, logs, or source control. The API status endpoint reports
provider/model/configuration and token counts but never returns credentials.
Credential validation makes a real provider request.

Google currently marks `gemini-3.5-flash-lite` stable and supports structured
outputs for it. `gemini-2.5-flash` is deprecated and automatically routes to
`gemini-3.5-flash-lite` as of December 1, 2026. Prefer the replacement model
identifier directly. See the official [model page](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite),
[structured-output guide](https://ai.google.dev/gemini-api/docs/structured-output),
and [deprecation schedule](https://ai.google.dev/gemini-api/docs/deprecations).

Provider timeouts and retry counts are bounded. Authentication, model access,
quota, rate-limit, timeout, provider outage, empty response, and invalid
structured-output failures have distinct error codes. Chat does not substitute
fabricated text after a provider failure; its local evidence-only response is
explicitly labeled when the provider is unconfigured or an answer fails
citation validation. Structured extraction fallback is tagged as heuristic or
`heuristic_provider_error` in extraction metadata.

## Deployment safeguards

- Keep `AUTH_ENABLED=true` and set a unique `JWT_SECRET` of at least 32
  characters using a secret manager.
- Use TLS and least-privilege credentials for PostgreSQL, Redis, and any
  external provider access.
- Configure `CORS_ORIGINS` for the actual trusted frontend origin.
- Do not expose unauthenticated demo mode to a network.
- The default Compose API port binds to loopback. Compose frontend and Neo4j
  ports still bind to all interfaces, and Neo4j has a development credential;
  restrict those ports and replace that credential before using the stack on a
  shared network.
- The application does not encrypt source documents or extracted text at rest.
  Use encrypted storage, backups, retention controls, and database access
  policies appropriate to the data.
- The current request limiter is process-local, not cluster-wide. Add shared
  rate limiting, monitoring, alerting, and backup/recovery procedures before
  internet-facing deployment.
- Use dedicated PostgreSQL/Redis instances and run Alembic migrations before
  starting the API and worker. Do not validate migrations or crash recovery
  against production services.

These settings are guidance, not evidence of production readiness or a security
certification. Run the normal and opt-in provider/infrastructure tests described
in [TESTING.md](./TESTING.md) against isolated resources before deployment.
