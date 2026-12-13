# Production deployment on Oracle Cloud

The Oracle VM/Docker Compose procedure below is retained as a separate
self-hosted option. The planned cloud deployment is described in
**Render + Supabase + Aiven + Vercel** below. Neither path is evidence of
production readiness or high availability. The existing `docker-compose.yml`
remains the local development setup.

## Render + Supabase + Aiven + Vercel

This layout uses a Render Web Service for the API, a Render Background Worker
for Celery, Supabase PostgreSQL and a **private** Supabase Storage bucket, Aiven
Valkey, and Vercel for the Vite frontend. Create/configure these services
manually; no cloud resources or deployment credentials are stored in the repo.
Render background workers require a paid plan; verify current pricing and
availability before choosing a service plan.

### Render API and worker

Create two Render services from this repository:

| Service | Type | Root directory | Dockerfile | Health/command |
|---|---|---|---|---|
| API | Web Service, Docker | `backend` | `Dockerfile.api` | Health path `/api/health`; image default Uvicorn command |
| Worker | Background Worker, Docker | `backend` | `Dockerfile.worker` | Image default Celery worker command |

Both images use Python 3.12 and install `backend/requirements.txt`. Keep one API
instance initially: rate limits and selected runtime state are process-local,
not shared across Render instances. Keep Celery enabled on both services and
configure the same environment variables on the API and worker, preferably
through one Render Environment Group. Do not add a local filesystem mount for
cloud documents; both processes read/write Supabase Storage using object keys.

Create one Render Environment Group and link it to both the API and Worker.
Upload the Supabase PostgreSQL CA certificate to that group as a Secret File
named `prod-ca-2021.crt`. Render exposes it to each Docker service at
`/etc/secrets/prod-ca-2021.crt`; the Docker images add the existing application
user (UID/GID 10001) to supplementary group 1000 so it can read the mounted
file. Keep the certificate out of the Docker build instructions and image.

Set these variables on **both** Render services; enter secret values only in
Render's secret environment-variable UI:

The placeholder-only variable reference is
[`deploy/render.env.example`](deploy/render.env.example). Use the existing
`backend/.env` as the private source for the configured credentials when
entering Render's environment settings; never upload or copy that file into
the repository. Preserve its `postgresql+psycopg://` and `rediss://` URL
formats, URL-encoding reserved characters in credentials. The example's
PostgreSQL connection uses libpq's `PGSSLMODE=verify-full` and
`PGSSLROOTCERT` settings, which Psycopg 3 honors without rewriting the existing
database URL. Provide the Supabase CA certificate as a readable file at the
configured Secret File path (`/etc/secrets/prod-ca-2021.crt`). If the URL
contains an `sslmode` parameter, it takes precedence over `PGSSLMODE` and must
also be `verify-full`.

```dotenv
APP_ENV=production
DATABASE_URL=postgresql+psycopg://<user>:<url-encoded-password>@<supabase-host>:<port>/<database>
DATABASE_AUTO_CREATE=false
PGSSLMODE=verify-full
PGSSLROOTCERT=/etc/secrets/prod-ca-2021.crt
REDIS_URL=rediss://<user>:<url-encoded-password>@<aiven-valkey-host>:<port>
CELERY_ENABLED=true

AUTH_ENABLED=true
JWT_SECRET=<random-secret-at-least-32-characters>
JWT_EXPIRE_MINUTES=60
CORS_ORIGINS=https://<your-production-vercel-origin>

AI_PROVIDER=gemini
GEMINI_API_KEY=<server-side-gemini-key>
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TIMEOUT_SECONDS=30
GEMINI_MAX_RETRIES=2

STORAGE_BACKEND=supabase
SUPABASE_URL=https://<project-ref>.supabase.co
SUPABASE_STORAGE_BUCKET=<private-bucket-name>
SUPABASE_SERVICE_ROLE_KEY=<server-side-service-role-key>
DATA_DIR=/tmp/insuregraph

MAX_UPLOAD_MB=25
MAX_UPLOAD_FILES=10
MAX_UPLOAD_REQUEST_MB=32
RATE_LIMIT_PER_MINUTE=120
PROCESSING_LEASE_SECONDS=60
PROCESSING_RECOVERY_INTERVAL_SECONDS=5
```

Use the Supabase-provided PostgreSQL URI and keep `postgresql+psycopg://` (the
backend normalizes `postgres://` and `postgresql://` to psycopg 3). If using a
Supabase pooler, choose a connection mode compatible with both SQLAlchemy and
Alembic, then validate it against a non-production database first. Do not run
`alembic upgrade head` from API or worker startup. Run it once per release from
a controlled Render one-off command/shell with the same `DATABASE_URL`:

```sh
python -m alembic upgrade head
```

Keep the Supabase bucket private. The service-role key bypasses bucket RLS and
must exist only in the API and worker backend environment, never in Vercel
variables, frontend code, browser storage, logs, or API responses. The backend
uses `supabase://` object keys, checks document ownership before serving or
deleting, and does not return private object URLs. Restrict key access in
Render, rotate any key that was exposed, and consider a narrower storage
credential if Supabase supports the required permissions for this workload.
If any database or storage credential was ever placed in a tracked example,
rotate it at the provider before deployment; removing it from the current file
does not remove it from Git history.

Aiven must provide a TLS Valkey URL (`rediss://`). The Celery broker and result
backend use certificate verification (`CERT_REQUIRED`) for `rediss://`;
non-TLS `redis://` development endpoints do not receive TLS-only connection
options. Check connectivity from both Render services after configuring the
environment. Never switch certificate verification off to work around a
certificate-chain issue.

### Vercel frontend

Import the same repository into Vercel and set:

- Root directory: `frontend`
- Framework preset: Vite
- Build command: `npm run build`
- Output directory: `dist`
- Production environment variable: `VITE_API_URL=https://<render-api-origin>`

`VITE_API_URL` is public and must contain only the API origin; the app adds
`/api`. Set backend `CORS_ORIGINS` to the exact production Vercel origin. Do
not allow `*` or preview domains unless they are deliberately approved.

### Cloud deployment checks and limits

Before switching production traffic, apply migrations to a dedicated test
database, run storage tests, upload/queue/retry/delete a synthetic document,
confirm Celery can reach both Aiven broker and result backend, and verify that
the Render worker can access the exact Supabase object created by the API.
Then run the migration once against the intended database only after reviewing
the migration plan and confirming backups. The current repository does not
include a Render/Vercel live deployment test.

The application still has process-local rate limiting/runtime state; use one
API instance until shared/distributed state and abuse controls are implemented.
Uploaded document bytes are held by a Supabase service-role backend, but the
application does not add its own encryption layer, retention policy, or
malware-scanning service. Establish Supabase backups/retention, account
registration controls, monitoring, and recovery procedures before storing
sensitive data.

## Architecture and persistent data

- Cloudflare Pages builds `frontend` using `npm ci` and `npm run build`, then
  publishes `frontend/dist`.
- Caddy is the only public container. It obtains and renews HTTPS certificates
  and proxies requests to FastAPI.
- FastAPI, Celery, PostgreSQL, and Redis run on a private Docker bridge network.
  PostgreSQL and Redis do not publish host ports.
- The PostgreSQL 18 volume is mounted at `/var/lib/postgresql`, as required by
  the PostgreSQL 18 container image. Redis uses AOF persistence.
- The named `uploads_data` volume is mounted at `/data/uploads` in both API and
  worker containers. The database stores absolute source-file paths and the
  worker reads those paths. Do not move the worker to another host or container
  platform without replacing this shared filesystem with object storage.
- Back up PostgreSQL and the upload volume independently, encrypt and store
  backups off the VM, and test restoration. `docker compose down -v` deletes
  these named volumes; do not use it to stop or update the service.

The VM is a single point of failure. Oracle Always Free capacity and
availability are not guaranteed; idle instances can be reclaimed. Keep the
public demo limited to synthetic documents. The application does not encrypt
source files or extracted text at the application layer.

## VM, DNS, and firewall

1. Provision an Oracle Linux VM with Docker Engine and the Docker Compose plugin.
   Verify the selected shape and volume are Always Free eligible if relying on
   the free tier. Keep PostgreSQL, Redis, and Docker's internal network private.
2. Create an API DNS record such as `api.example.com` pointing to the VM's
   public address. Set `PUBLIC_DOMAIN` to that hostname. Use a Cloudflare Pages
   hostname or custom Pages domain for the frontend.
3. Configure both the OCI security list/NSG and the VM firewall:
   - Allow inbound TCP 80 and 443 for Caddy and certificate issuance.
   - Allow inbound TCP 22 only from the administrator's fixed IP/range.
   - Do **not** allow inbound 5432 (PostgreSQL), 6379 (Redis), 8000 (FastAPI),
     or 2019 (Caddy admin API).
   - UDP 443 is optional for HTTP/3; TCP 443 remains required.
4. If Cloudflare's orange-cloud proxy is enabled for the API record, set its
   origin TLS mode to Full (strict) and verify certificate issuance and renewal
   through the proxy. DNS-only is the simpler initial setup.

## Secrets and environment

Copy `deploy/production.env.example` to `.env.production` on the VM. The root
`.gitignore` excludes `.env.*`; keep the real file outside source control and
restrict it to the deployment account (`chmod 600 .env.production`). Replace
every placeholder. Use independent random URL-safe/hex secrets for
`POSTGRES_ADMIN_PASSWORD`, `APP_DB_PASSWORD`, `REDIS_PASSWORD`, and `JWT_SECRET`.
If passwords contain URI-reserved characters, URL-encode them in connection
URLs. Never put API keys in `VITE_*` variables.

Required settings:

```dotenv
PUBLIC_DOMAIN=<api-hostname>
ACME_EMAIL=<certificate-contact-email>
UPLOAD_REQUEST_MAX_SIZE=32MB

POSTGRES_DB=<database-name>
POSTGRES_ADMIN_PASSWORD=<random-admin-secret>
APP_DB_USER=<non-superuser-application-role>
APP_DB_PASSWORD=<random-application-secret>
DATABASE_URL=postgresql+psycopg://<app-user>:<app-password>@db:5432/<database-name>
DATABASE_AUTO_CREATE=false

REDIS_PASSWORD=<random-hex-secret>
REDIS_URL=redis://:<redis-password>@redis:6379/0
CELERY_ENABLED=true

AUTH_ENABLED=true
JWT_SECRET=<random-secret-at-least-32-characters>
JWT_EXPIRE_MINUTES=60
CORS_ORIGINS=https://<exact-cloudflare-pages-origin>

AI_PROVIDER=gemini
GEMINI_API_KEY=<server-side-gemini-key>
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TIMEOUT_SECONDS=30
GEMINI_MAX_RETRIES=2

DATA_DIR=/data/uploads
MAX_UPLOAD_MB=25
MAX_UPLOAD_FILES=10
ASYNC_PROCESSING_THRESHOLD_MB=5
PROCESSING_LEASE_SECONDS=60
PROCESSING_RECOVERY_INTERVAL_SECONDS=5
```

`AUTH_ENABLED=true` is enforced by the production Compose configuration. The
application refuses to start if `JWT_SECRET` is shorter than 32 characters.
The PostgreSQL init script creates a non-superuser application role; migrations
and application queries use that role, not the PostgreSQL administrator.
`deploy/postgres-init/01-create-app-user.sh` runs only when PostgreSQL initializes
an empty volume. Changing a password later requires a coordinated database and
environment update; changing the environment file alone does not rotate it.

The Gemini API key stays in the backend environment. Google AI Studio's free
tier has limited model access and different data-use terms than the paid tier;
do not use real insurance or personal documents with a free-tier key.

`AI_PROVIDER` accepts `gemini` or `openai` and defaults to `gemini`. To use
OpenAI instead, set `AI_PROVIDER=openai`, `OPENAI_API_KEY=<server-side-key>`,
and `OPENAI_MODEL=gpt-4o-mini`; OpenAI timeout and retry settings are
`OPENAI_TIMEOUT_SECONDS` and `OPENAI_MAX_RETRIES`. Keep the unused provider's
key empty. Provider status and validation never return API keys, and provider
validation makes a real provider request. Authentication, model access, quota,
rate-limit, timeout, provider outage, empty-response, and invalid-structured
output errors are distinct. A failed live generation is not reported as a
successful model answer; any local evidence-only fallback is labeled as such.

## Upload bounds and storage

The API rejects more than `MAX_UPLOAD_FILES` files per request and enforces
`MAX_UPLOAD_MB` per file. An ASGI request-body limit enforces
`MAX_UPLOAD_REQUEST_MB` (32 MB by default) even when the request uses chunked
transfer encoding. Caddy separately limits the total multipart request body
with `UPLOAD_REQUEST_MAX_SIZE`; keep it aligned with the application limit and
larger than the largest individual file plus multipart overhead. Raise all
relevant limits deliberately and account for temporary-disk usage under
concurrent uploads.

Both API and worker must see the same persistent directory at the exact same
container path (`/data/uploads`). The API writes original files there; the
worker reads them after claiming a durable PostgreSQL job. The named Docker
volume persists across container recreation but is not a backup or shared
storage across machines. Back up `uploads_data` together with PostgreSQL so
source paths and database rows remain consistent. Object storage such as R2
requires an application storage-adapter change and is not configured here.

## Build, migration, and startup

Run these commands from the repository root on the VM. Create and edit
`.env.production` before running Compose; do not paste secret values into shell
history or deployment logs.

```sh
cp deploy/production.env.example .env.production
chmod 600 .env.production
# Edit .env.production and replace all placeholders.

docker compose --env-file .env.production -f docker-compose.production.yml config --quiet
docker compose --env-file .env.production -f docker-compose.production.yml build
docker compose --env-file .env.production -f docker-compose.production.yml up -d --wait db redis
```

Run migrations **once per release**, after PostgreSQL is healthy and before
starting/updating API or worker containers. Do not put migrations in container
startup commands or run them from multiple replicas:

```sh
docker compose --env-file .env.production -f docker-compose.production.yml run --rm --no-deps api alembic upgrade head
```

Then start the API, worker, and proxy:

```sh
docker compose --env-file .env.production -f docker-compose.production.yml up -d --wait api worker proxy
docker compose --env-file .env.production -f docker-compose.production.yml ps
docker compose --env-file .env.production -f docker-compose.production.yml logs --tail=100 api worker proxy
```

The API image includes `alembic.ini` and the migration scripts. Compose health
checks cover PostgreSQL, Redis, API readiness, Celery worker responsiveness,
and Caddy's local admin endpoint. `/api/health` reports whether authentication
is required and separately reports database, broker, and worker availability.
It returns HTTP 200 with `status: "degraded"` when the API and broker are
available but no Celery worker responds; queued document processing then waits
for a worker. Database or broker failures return a generic 503 with safe
dependency status fields. The endpoint does not expose document counts or
provider configuration. Provider status and credential validation require an
authenticated user. Credential validation is additionally limited to three
requests per minute per client IP on this single API process.

The application's request limiter is process-local, not shared across replicas
or restarts. The upload and generic API limits are controlled by
`RATE_LIMIT_PER_MINUTE` (upload requests are capped at 10/minute and credential
validation at 3/minute per observed client IP). Do not scale API replicas or
rely on these limits as a distributed abuse-control system without adding a
shared limiter at the proxy or application layer.

## Cloudflare Pages frontend

Configure the Pages project with:

- Root directory: `frontend`
- Build command: `npm ci && npm run build`
- Build output directory: `dist`
- Build environment variable: `VITE_API_URL=https://<api-hostname>`

`VITE_API_URL` must be the API origin only; the app appends `/api`. Set
`CORS_ORIGINS` on the backend to the exact production Pages origin (and any
separately approved custom frontend origin), without a path or wildcard.
Changing this Vite variable requires a new frontend build.

## Local preflight and smoke checks

Before exposing the VM publicly, verify the Compose file without starting
services, then perform a local stack test with synthetic data:

```sh
docker compose --env-file .env.production -f docker-compose.production.yml config --quiet
docker compose --env-file .env.production -f docker-compose.production.yml build
docker compose --env-file .env.production -f docker-compose.production.yml up -d --wait db redis
docker compose --env-file .env.production -f docker-compose.production.yml run --rm --no-deps api alembic upgrade head
docker compose --env-file .env.production -f docker-compose.production.yml up -d --wait api worker proxy
curl --fail https://<api-hostname>/api/health
```

Then check registration/login, rejected unauthenticated provider validation,
the configured per-file and total request limits, one synchronous upload, one
queued upload, worker recovery, deletion, and restoration from backups. Do not
interpret a passing health check or test suite as evidence of high availability,
security certification, or readiness for sensitive production data.

Public registration currently has no email verification or administrator
approval. Rate limits are process-local, and uploaded files are not encrypted
by the application. Before accepting untrusted users or sensitive documents,
add an account-registration policy, shared abuse controls, retention and
deletion procedures, monitoring/alerting, and encrypted backup/restore
operations. Uvicorn only trusts forwarded headers from loopback by default;
the API rate limiter therefore sees the immediate proxy address in these
deployments, not a verified end-user IP. Do not change the trusted-proxy
setting to `*` on a publicly reachable API. Use a provider-documented trusted
proxy range and a shared rate limiter before relying on client-IP quotas.
