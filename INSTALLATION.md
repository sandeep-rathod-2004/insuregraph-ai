# Installation

## Local SQLite development (Windows)

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set these local values in `backend/.env`:

```dotenv
DATABASE_URL=sqlite:///./insuregraph.db
DATABASE_AUTO_CREATE=true
AUTH_ENABLED=false
CELERY_ENABLED=false
```

Start API:

```powershell
uvicorn app.main:app --reload
```

Start frontend from another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

## PostgreSQL

Create a database/user, configure `DATABASE_URL` with the psycopg driver, set `DATABASE_AUTO_CREATE=false`, then from `backend` run:

```powershell
.\.venv\Scripts\alembic.exe upgrade head
```

Apply migrations before starting the API after each schema release.

## Optional background jobs

Run Redis and set `REDIS_URL` and `CELERY_ENABLED=true`. Start the worker from `backend`:

```powershell
.\.venv\Scripts\celery.exe -A app.celery_app.celery_app worker --loglevel=INFO --pool=solo
```

Large files at/above `ASYNC_PROCESSING_THRESHOLD_MB` are queued. For production workers, use an OS/process pool supported by the deployment platform and a shared, access-controlled `DATA_DIR`.

For OCR, install Tesseract OCR and ensure `tesseract` is on `PATH`. Encrypted PDFs must be supplied with the multipart `password` field; those uploads run synchronously so passwords are not sent through the task queue.
