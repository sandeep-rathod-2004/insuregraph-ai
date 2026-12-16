import asyncio
import logging
import mimetypes
import os
import re
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import quote
from uuid import uuid4

import networkx as nx
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError
from redis import Redis
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .auth import current_user, ensure_auth_configuration, hash_password, issue_token, verify_password
from .config import (
    APP_NAME, ASYNC_PROCESSING_THRESHOLD_MB, AUTH_ENABLED, CHAT_MIN_RELEVANCE_SCORE, CELERY_ENABLED,
    CORS_ORIGINS, DATABASE_AUTO_CREATE, DATABASE_URL, MAX_UPLOAD_FILES,
    MAX_UPLOAD_MB, MAX_UPLOAD_REQUEST_MB, RAG_MAX_CONTEXT_CHARS, REDIS_URL,
    RATE_LIMIT_PER_MINUTE, JWT_EXPIRE_MINUTES,
)
from .database import SessionLocal, get_db, initialize_database
from .db_models import (
    ChatConversation, ChatMessage, Document, DocumentChunk, DocumentDeletion, EvaluationRun,
    GoldenDataset, GoldenDatasetChunk, GoldenDatasetVersion, GoldenExample, GraphNode,
    HumanEvaluation, ProcessingJob, User, WorkflowRun,
    utc_now,
)
from .deletion_jobs import (
    DocumentDeletionConflict,
    begin_document_deletion,
    process_document_deletion,
    recover_document_deletions,
)
from .document_service import chunks_for_owner, document_to_dict
from .graph_store import restore_graph
from .ingestion import ExtractionError
from .knowledge_graph import add_document_graph, shortest_path, traverse
from .llm import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    generate_answer,
    generate_general_answer,
    generate_structured_extract,
    is_document_specific_question,
    judge_answer,
)
from .models import (
    ChatConversationCreate, ChatConversationRename, ChatRequest, EvaluationExample,
    EvaluationRequest,
    GoldenDatasetCreate, GoldenDatasetUpdate, GoldenDatasetVersionCreate,
    GoldenExampleInput, GraphQuery, HumanEvaluationRequest, LoginRequest,
    RegisterRequest, UserPreferences, UserSettingsUpdate, VersionedGoldenDataset,
    WorkflowRequest,
)
from .providers import ProviderError, provider
from .processing_jobs import (
    PROCESSING_RECOVERY_INTERVAL_SECONDS,
    ProcessingJobConflict,
    create_processing_job,
    create_retry_processing_job,
    dispatch_job,
    execute_processing_job,
    recover_processing_jobs,
)
from .retrieval import retriever
from .state import state
from .storage import (
    InvalidSourceKeyError,
    StorageError,
    read_source,
    remove_source,
    save_source,
    source_exists,
)
from .workflow import run_workflow
from .workflow_runs import (
    recover_stale_workflows,
    record_workflow_failure,
    workflow_heartbeat,
)

logger = logging.getLogger("insuregraph.api")
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_UPLOAD_REQUEST_BYTES = MAX_UPLOAD_REQUEST_MB * 1024 * 1024
MAX_EVALUATION_REQUEST_BYTES = 16 * 1024 * 1024


class UploadRequestTooLarge(Exception):
    pass


class UploadRequestSizeLimitMiddleware:
    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] != "/api/documents/upload"
        ):
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError:
                await self._send_error(send, 400, "invalid_content_length", "Invalid request size.")
                return
            if declared_size < 0:
                await self._send_error(send, 400, "invalid_content_length", "Invalid request size.")
                return
            if declared_size > self.max_bytes:
                await self._send_error(send, 413, "upload_request_too_large", "Upload request exceeds the configured limit.")
                return

        received_size = 0

        async def limited_receive():
            nonlocal received_size
            message = await receive()
            if message["type"] == "http.request":
                received_size += len(message.get("body", b""))
                if received_size > self.max_bytes:
                    raise UploadRequestTooLarge()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except UploadRequestTooLarge:
            await self._send_error(send, 413, "upload_request_too_large", "Upload request exceeds the configured limit.")

    @staticmethod
    async def _send_error(send, status_code: int, code: str, message: str):
        body = (
            '{"detail":{"code":"' + code + '","message":"' + message + '"}}'
        ).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})


class EvaluationRequestTooLarge(Exception):
    pass


class EvaluationRequestSizeLimitMiddleware:
    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] != "/api/evaluation/run"
        ):
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError:
                await self._send_error(send, 400, "invalid_content_length", "Invalid request size.")
                return
            if declared_size < 0:
                await self._send_error(send, 400, "invalid_content_length", "Invalid request size.")
                return
            if declared_size > self.max_bytes:
                await self._send_error(
                    send,
                    413,
                    "evaluation_request_too_large",
                    "Evaluation request exceeds the configured limit.",
                )
                return

        received_size = 0
        request_too_large = False

        async def limited_receive():
            nonlocal received_size, request_too_large
            message = await receive()
            if message["type"] == "http.request":
                received_size += len(message.get("body", b""))
                if received_size > self.max_bytes:
                    request_too_large = True
                    await self._send_error(
                        send,
                        413,
                        "evaluation_request_too_large",
                        "Evaluation request exceeds the configured limit.",
                    )
                    raise EvaluationRequestTooLarge()
            return message

        async def limited_send(message):
            if not request_too_large:
                await send(message)

        try:
            await self.app(scope, limited_receive, limited_send)
        except EvaluationRequestTooLarge:
            if not request_too_large:
                await self._send_error(
                    send,
                    413,
                    "evaluation_request_too_large",
                    "Evaluation request exceeds the configured limit.",
                )

    @staticmethod
    async def _send_error(send, status_code: int, code: str, message: str):
        body = (
            '{"detail":{"code":"' + code + '","message":"' + message + '"}}'
        ).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})


@asynccontextmanager
async def lifespan(application: FastAPI):
    ensure_auth_configuration()
    if DATABASE_URL.startswith("sqlite") and DATABASE_AUTO_CREATE:
        initialize_database()
    with SessionLocal() as db:
        restore_graph(db)
    application.state.rate_buckets = {}
    if CELERY_ENABLED:
        await asyncio.to_thread(recover_processing_jobs)
    await asyncio.to_thread(recover_document_deletions)
    await asyncio.to_thread(recover_stale_workflows)

    async def recovery_loop():
        while True:
            await asyncio.sleep(PROCESSING_RECOVERY_INTERVAL_SECONDS)
            try:
                if CELERY_ENABLED:
                    await asyncio.to_thread(recover_processing_jobs)
                await asyncio.to_thread(recover_document_deletions)
                await asyncio.to_thread(recover_stale_workflows)
            except Exception as exc:
                logger.error("Periodic recovery failed (%s).", type(exc).__name__)

    recovery_task = asyncio.create_task(recovery_loop())
    try:
        yield
    finally:
        if recovery_task is not None:
            recovery_task.cancel()
            try:
                await recovery_task
            except asyncio.CancelledError:
                pass


app = FastAPI(
    title=APP_NAME,
    version="2.0.0",
    description="Document intelligence, retrieval, knowledge graph, and evaluation API.",
    lifespan=lifespan,
)
app.add_middleware(
    UploadRequestSizeLimitMiddleware,
    max_bytes=MAX_UPLOAD_REQUEST_BYTES,
)
app.add_middleware(
    EvaluationRequestSizeLimitMiddleware,
    max_bytes=MAX_EVALUATION_REQUEST_BYTES,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "Accept",
        "X-Evaluation-Provider-Opt-In",
    ],
)


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    if request.url.path == "/api/health":
        return await call_next(request)
    client = request.client.host if request.client else "unknown"
    if request.url.path == "/api/documents/upload":
        bucket = "upload"
    elif request.url.path == "/api/llm/validate":
        bucket = "llm_validation"
    else:
        bucket = re.sub(r"/[0-9a-fA-F-]{20,}", "/{id}", request.url.path)
    now = time.monotonic()
    entries = request.app.state.rate_buckets.setdefault((client, bucket), [])
    entries[:] = [stamp for stamp in entries if now - stamp < 60]
    limit = (
        min(RATE_LIMIT_PER_MINUTE, 10)
        if bucket == "upload"
        else min(RATE_LIMIT_PER_MINUTE, 3)
        if bucket == "llm_validation"
        else RATE_LIMIT_PER_MINUTE
    )
    if len(entries) >= limit:
        return JSONResponse(
            status_code=429,
            content={"detail": {"code": "rate_limited", "message": "Too many requests. Retry later."}},
            headers={"Retry-After": "60"},
        )
    entries.append(now)
    if len(request.app.state.rate_buckets) > 10_000:
        for key, stamps in list(request.app.state.rate_buckets.items()):
            stamps[:] = [stamp for stamp in stamps if now - stamp < 60]
            if not stamps:
                request.app.state.rate_buckets.pop(key, None)
    return await call_next(request)


app.state.rate_buckets = {}


def _owner_filter(statement, user: User | None):
    if AUTH_ENABLED:
        return statement.where(Document.owner_id == user.id if user else Document.owner_id.is_(None))
    return statement


def _golden_owner_scope(user: User | None) -> tuple[str | None, str]:
    owner_id = user.id if user else None
    return owner_id, owner_id or "public"


def _settings_for_user(user: User) -> dict:
    return {
        "email": user.email,
        "preferences": UserPreferences.model_validate(user.preferences or {}).model_dump(),
    }


def _golden_dataset_for_owner(
    db: Session,
    dataset_id: str,
    user: User | None,
) -> GoldenDataset | None:
    _owner_id, scope_key = _golden_owner_scope(user)
    return db.scalar(
        select(GoldenDataset).where(
            GoldenDataset.id == dataset_id,
            GoldenDataset.scope_key == scope_key,
        )
    )


def _golden_version_for_owner(
    db: Session,
    dataset_id: str,
    version: str,
    user: User | None,
) -> GoldenDatasetVersion | None:
    _owner_id, scope_key = _golden_owner_scope(user)
    return db.scalar(
        select(GoldenDatasetVersion)
        .join(GoldenDataset, GoldenDataset.id == GoldenDatasetVersion.dataset_id)
        .where(
            GoldenDatasetVersion.dataset_id == dataset_id,
            GoldenDatasetVersion.version == version,
            GoldenDataset.scope_key == scope_key,
        )
    )


def _golden_examples_for_version(
    db: Session,
    version_id: str,
) -> list[GoldenExample]:
    return list(db.scalars(
        select(GoldenExample)
        .where(GoldenExample.dataset_version_id == version_id)
        .order_by(
            GoldenExample.position,
            GoldenExample.created_at,
            GoldenExample.id,
        )
    ).all())


def _golden_version_chunks(
    db: Session,
    version: GoldenDatasetVersion,
    owner_id: str | None,
) -> list[dict]:
    if version.corpus_mode == "owner":
        return chunks_for_owner(db, owner_id)
    statement = (
        select(DocumentChunk, Document.filename)
        .join(Document, Document.id == DocumentChunk.document_id)
        .join(
            GoldenDatasetChunk,
            GoldenDatasetChunk.chunk_id == DocumentChunk.id,
        )
        .where(
            GoldenDatasetChunk.dataset_version_id == version.id,
            DocumentChunk.owner_id == owner_id,
        )
        .order_by(DocumentChunk.chunk_index, DocumentChunk.id)
    )
    return [
        {
            "id": chunk.id,
            "document_id": chunk.document_id,
            "filename": filename,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
        }
        for chunk, filename in db.execute(statement).all()
    ]


def _golden_example_to_dict(item: GoldenExample) -> dict:
    return {
        "id": item.id,
        "question": item.question,
        "expected_answer": item.expected_answer,
        "expected_keywords": item.expected_keywords,
        "expected_entities": item.expected_entities,
        "expected_extracted_entities": item.expected_extracted_entities,
        "expected_relationships": item.expected_relationships,
        "relevant_document_ids": item.relevant_document_ids,
        "relevant_chunk_ids": item.relevant_chunk_ids,
        "extraction_text": item.extraction_text,
        "evaluate_extraction": item.evaluate_extraction,
        "dataset_version": item.dataset_version,
        "top_k": item.top_k,
        "min_score": item.min_score,
        "position": item.position,
        "created_at": item.created_at,
        "updated_at": item.updated_at,
    }


def _golden_example_input(item: GoldenExample) -> EvaluationExample:
    values = _golden_example_to_dict(item)
    return EvaluationExample.model_validate({
        key: values[key]
        for key in EvaluationExample.model_fields
    })


def _golden_dataset_to_dict(dataset: GoldenDataset) -> dict:
    return {
        "id": dataset.id,
        "name": dataset.name,
        "legacy": dataset.legacy,
        "created_at": dataset.created_at,
        "updated_at": dataset.updated_at,
    }


def _golden_version_to_dict(
    version: GoldenDatasetVersion,
    examples: list[GoldenExample],
    chunks: list[dict],
) -> dict:
    return {
        "dataset_id": version.dataset_id,
        "version": version.version,
        "schema_version": version.schema_version,
        "status": version.status,
        "corpus_mode": version.corpus_mode,
        "published_at": version.published_at,
        "created_at": version.created_at,
        "updated_at": version.updated_at,
        "chunks": chunks,
        "examples": [_golden_example_to_dict(item) for item in examples],
    }


def _chat_conversation_filter(statement, user: User | None):
    if not AUTH_ENABLED:
        return statement
    return statement.where(
        ChatConversation.owner_id == user.id if user else ChatConversation.owner_id.is_(None)
    )


def _conversation_owner_id(user: User | None) -> str | None:
    if AUTH_ENABLED and user is None:
        raise HTTPException(status_code=401, detail="A valid bearer token is required.")
    return user.id if user else None


def _get_chat_conversation(
    db: Session,
    conversation_id: str,
    user: User | None,
) -> ChatConversation:
    statement = _chat_conversation_filter(
        select(ChatConversation).where(ChatConversation.id == conversation_id),
        user,
    )
    conversation = db.scalar(statement)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conversation


def _conversation_title(question: str) -> str:
    normalized = " ".join(question.split())
    return normalized[:117] + "..." if len(normalized) > 120 else normalized or "New chat"


def _is_document_summary_question(question: str) -> bool:
    return bool(re.search(
        r"\b(?:summar(?:y|ize|ise|izing|ising)|overview|key\s+concepts?)\b",
        question,
        flags=re.IGNORECASE,
    ))


def _mentions_document_filename(question: str) -> bool:
    return bool(re.search(
        r"\b[\w][\w .()'-]{0,255}\.(?:pdf|docx?|pptx?|xlsx?|csv|txt|md|html?|rtf|ya?ml|json|xml|log|"
        r"png|jpe?g|tiff?|bmp|webp)\b",
        question,
        flags=re.IGNORECASE,
    ))


def _chat_answer_type(generation_mode: str) -> str:
    if generation_mode == "general_ai":
        return "general_ai"
    if generation_mode == "insufficient_context":
        return "insufficient_context"
    if generation_mode.endswith("_cited_answer"):
        return "document_grounded"
    return "legacy_unclassified"


def _chat_answer_label(answer_type: str) -> str:
    return {
        "document_grounded": "Grounded in uploaded documents",
        "general_ai": "General AI — not verified against uploaded documents.",
        "insufficient_context": "Uploaded documents do not contain sufficient evidence.",
        "legacy_unclassified": "Earlier answer — source status unavailable.",
    }.get(answer_type, "Earlier answer — source status unavailable.")


def _get_document(db: Session, document_id: str, user: User | None) -> Document:
    statement = _owner_filter(select(Document).where(Document.id == document_id), user)
    document = db.scalar(statement)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return document


def _restore_graph_after_rollback(db: Session, document_id: str) -> None:
    try:
        restore_graph(db)
    except Exception as exc:
        logger.error(
            "Could not restore the in-memory graph after deletion rollback for %s (%s).",
            document_id,
            type(exc).__name__,
        )


def _document_graph(db: Session, user: User | None) -> nx.Graph:
    graph = nx.MultiGraph()
    statement = _owner_filter(
        select(Document).where(Document.status == "COMPLETED"), user
    )
    for document in db.scalars(statement).all():
        if document.extracted_text:
            add_document_graph(document.id, document.filename, document.extracted_text, graph=graph)
    return graph


@app.get("/api/health")
def health(db: Session = Depends(get_db)):
    dependencies = {
        "database": "unavailable",
        "broker": "not_required" if not CELERY_ENABLED else "not_checked",
        "worker": "not_required" if not CELERY_ENABLED else "not_checked",
    }
    try:
        db.execute(text("SELECT 1"))
        dependencies["database"] = "available"
    except Exception as exc:
        logger.warning("Readiness probe failed (%s).", type(exc).__name__)
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "auth_required": AUTH_ENABLED,
                "processing_ready": False,
                "dependencies": dependencies,
            },
        )

    if CELERY_ENABLED:
        dependencies["broker"] = "unavailable"
        dependencies["worker"] = "unavailable"
        try:
            redis_client = Redis.from_url(
                REDIS_URL,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            try:
                redis_client.ping()
            finally:
                redis_client.close()
            dependencies["broker"] = "available"
        except Exception as exc:
            logger.warning("Readiness probe failed (%s).", type(exc).__name__)
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unavailable",
                    "auth_required": AUTH_ENABLED,
                    "processing_ready": False,
                    "dependencies": dependencies,
                },
            )

        try:
            from .celery_app import celery_app

            if celery_app.control.ping(timeout=1):
                dependencies["worker"] = "available"
        except Exception as exc:
            logger.warning("Celery worker readiness probe failed (%s).", type(exc).__name__)

    processing_ready = (
        not CELERY_ENABLED
        or (dependencies["broker"] == "available" and dependencies["worker"] == "available")
    )
    return {
        "status": "ok" if processing_ready else "degraded",
        "auth_required": AUTH_ENABLED,
        "processing_ready": processing_ready,
        "dependencies": dependencies,
    }


@app.get("/api/llm/status")
def llm_status(_user: User | None = Depends(current_user)):
    return {**provider.status(), "auth_required": AUTH_ENABLED}


@app.get("/api/settings")
def get_user_settings(user: User | None = Depends(current_user)):
    if user is None:
        raise HTTPException(status_code=401, detail="A valid bearer token is required.")
    return _settings_for_user(user)


@app.patch("/api/settings")
def update_user_settings(
    payload: UserSettingsUpdate,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    if user is None:
        raise HTTPException(status_code=401, detail="A valid bearer token is required.")
    if payload.email is not None:
        user.email = payload.email
    if payload.preferences is not None:
        user.preferences = payload.preferences.model_dump()
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists.",
        ) from exc
    return _settings_for_user(user)


@app.post("/api/llm/validate")
def validate_llm_credentials(_user: User | None = Depends(current_user)):
    return provider.validate_credentials()


@app.post("/api/auth/register", status_code=201)
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    if not AUTH_ENABLED:
        raise HTTPException(status_code=503, detail="Authentication is disabled by server configuration.")
    user = User(id=str(uuid4()), email=payload.email, password_hash=hash_password(payload.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    return {"access_token": issue_token(user), "token_type": "bearer", "expires_in": JWT_EXPIRE_MINUTES * 60}


@app.post("/api/auth/login")
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    if not AUTH_ENABLED:
        raise HTTPException(status_code=503, detail="Authentication is disabled by server configuration.")
    user = db.scalar(select(User).where(User.email == payload.email.strip().lower()))
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="This account is disabled.")
    return {"access_token": issue_token(user), "token_type": "bearer", "expires_in": JWT_EXPIRE_MINUTES * 60}


@app.post("/api/documents/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    password: str | None = Form(default=None),
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    if len(files) > MAX_UPLOAD_FILES:
        for uploaded in files:
            await uploaded.close()
        raise HTTPException(
            status_code=413,
            detail={
                "code": "TOO_MANY_FILES",
                "message": f"An upload request may contain at most {MAX_UPLOAD_FILES} files.",
            },
        )
    results = []
    for uploaded in files:
        filename = Path(uploaded.filename or "unnamed").name[:512]
        document_id = str(uuid4())
        source_path = None
        document = Document(
            id=document_id,
            owner_id=user.id if user else None,
            filename=filename,
            status="PENDING",
        )
        db.add(document)
        db.commit()
        try:
            data = await uploaded.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                raise ExtractionError("FILE_TOO_LARGE", f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.", "Split or compress the file and upload it again.")
            if not data:
                raise ExtractionError("EMPTY_FILE", "The uploaded file is empty.", "Upload a file with content.")
            source_path = save_source(document_id, data)
            document.size = len(data)
            document.source_path = str(source_path)
            is_async = CELERY_ENABLED and not password and len(data) >= ASYNC_PROCESSING_THRESHOLD_MB * 1024 * 1024
            job = create_processing_job(db, document)
            if is_async:
                document.status = "QUEUED"
            db.commit()
            if is_async:
                dispatch_job(job.id)
                results.append(document_to_dict(document))
                continue
            execute_processing_job(job.id, password=password)
            db.refresh(document)
            results.append(document_to_dict(document))
        except ExtractionError as exc:
            db.rollback()
            document = db.get(Document, document_id)
            if document:
                document.status = "FAILED"
                document.error = {
                    "filename": filename,
                    "error_code": exc.code,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "suggested_action": exc.suggested_action,
                }
                db.commit()
            results.append(document_to_dict(document) if document else {"id": document_id, "status": "FAILED"})
        except Exception as exc:
            db.rollback()
            document = db.get(Document, document_id)
            if document:
                document.status = "FAILED"
                document.error = {
                    "filename": filename,
                    "error_code": "UPLOAD_FAILED",
                    "error_type": type(exc).__name__,
                    "error_message": "Upload could not be stored or queued.",
                    "suggested_action": "Check the configured data directory and background queue, then retry.",
                }
                db.commit()
            if source_path:
                try:
                    remove_source(str(source_path))
                except (InvalidSourceKeyError, StorageError) as cleanup_error:
                    logger.error(
                        "Could not clean up source for failed upload %s (%s).",
                        document_id,
                        type(cleanup_error).__name__,
                    )
            logger.warning("Document upload failed (%s).", type(exc).__name__)
            results.append(document_to_dict(document) if document else {"id": document_id, "status": "FAILED"})
        finally:
            await uploaded.close()
    return {"results": results}


@app.get("/api/documents")
def list_documents(user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    statement = _owner_filter(select(Document).order_by(Document.created_at.desc()), user)
    return [document_to_dict(document) | {"error": document.error} for document in db.scalars(statement).all()]


@app.get("/api/documents/{document_id}")
def get_document(document_id: str, user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    document = _get_document(db, document_id, user)
    return document_to_dict(document) | {"error": document.error}


@app.get("/api/documents/{document_id}/file")
def get_document_file(document_id: str, user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    document = _get_document(db, document_id, user)
    if not document.source_path:
        raise HTTPException(status_code=410, detail="The original document file is unavailable.")

    try:
        content = read_source(document.source_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=410, detail="The original document file is unavailable.") from exc
    except (InvalidSourceKeyError, StorageError) as exc:
        logger.warning("Original document read failed (%s).", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Document storage is temporarily unavailable.") from exc

    filename = re.sub(r"[\r\n\\/]", "_", document.filename)
    fallback_filename = re.sub(r"[^A-Za-z0-9._ -]", "_", filename).strip(" .") or "document"
    encoded_filename = quote(filename, safe="")
    is_pdf = filename.lower().endswith(".pdf") and content.startswith(b"%PDF-")
    disposition = "inline" if is_pdf else "attachment"
    media_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    if filename.lower().endswith(".pdf"):
        media_type = "application/pdf" if is_pdf else "application/octet-stream"

    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Cache-Control": "private, no-store",
            "Content-Disposition": (
                f"{disposition}; filename=\"{fallback_filename}\"; "
                f"filename*=UTF-8''{encoded_filename}"
            ),
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.get("/api/documents/{document_id}/preview")
def preview_document(document_id: str, user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    document = _get_document(db, document_id, user)
    if document.status != "COMPLETED":
        raise HTTPException(status_code=409, detail=document.error or {"message": "Document is not ready for preview."})
    text_content = document.extracted_text or ""
    return {"document_id": document_id, "filename": document.filename, "text": text_content[:10000], "truncated": len(text_content) > 10000}


@app.post("/api/documents/{document_id}/extract")
def extract_document(document_id: str, user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    document = _get_document(db, document_id, user)
    if document.status != "COMPLETED" or not document.extracted_text:
        raise HTTPException(status_code=409, detail="Document processing is not complete.")
    source_chunks = [
        {
            "id": chunk.id,
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
        }
        for chunk in db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
    ]
    return generate_structured_extract(
        document.extracted_text,
        document.filename,
        document_id=document.id,
        source_chunks=source_chunks,
    )


@app.post("/api/documents/{document_id}/retry")
def retry_document(
    document_id: str,
    password: str | None = Form(default=None),
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    document = _get_document(db, document_id, user)
    if document.status not in {"FAILED", "QUEUED"}:
        raise HTTPException(status_code=409, detail="Only failed or queued documents can be retried.")
    if not document.source_path:
        raise HTTPException(status_code=410, detail="The retained source file is unavailable; upload the document again.")
    try:
        retained_source_exists = source_exists(document.source_path)
    except InvalidSourceKeyError as exc:
        logger.error("Stored source key failed validation for document %s.", document.id)
        raise HTTPException(status_code=500, detail="The retained document source location is invalid.") from exc
    except StorageError as exc:
        logger.warning(
            "Could not check retained source for document %s (%s).",
            document.id,
            type(exc).__name__,
        )
        raise HTTPException(status_code=503, detail="Document storage is temporarily unavailable.") from exc
    if not retained_source_exists:
        raise HTTPException(status_code=410, detail="The retained source file is unavailable; upload the document again.")
    active_job = db.scalar(
        select(ProcessingJob)
        .where(
            ProcessingJob.document_id == document.id,
            ProcessingJob.status.in_(("PENDING", "QUEUED", "PROCESSING")),
        )
        .limit(1)
    )
    if active_job is not None:
        if (
            document.status == "QUEUED"
            and active_job.id == document.task_id
            and not password
        ):
            db.rollback()
            dispatch_job(active_job.id)
            return document_to_dict(document)
        if (
            document.status != "QUEUED"
            or active_job.id != document.task_id
            or active_job.status == "PROCESSING"
        ):
            db.rollback()
            raise HTTPException(status_code=409, detail="A processing job is already active for this document.")
        superseded = db.execute(
            update(ProcessingJob)
            .where(
                ProcessingJob.id == active_job.id,
                ProcessingJob.status.in_(("PENDING", "QUEUED")),
            )
            .values(
                status="FAILED",
                dispatching_until=None,
                last_error={
                    "error_code": "MANUAL_RETRY",
                    "error_type": "SupersededJob",
                    "error_message": "This queued job was superseded by a password-protected retry.",
                },
            )
        ).rowcount
        if superseded != 1:
            db.rollback()
            raise HTTPException(status_code=409, detail="A worker claimed the job; retry after it finishes.")
    try:
        job = create_retry_processing_job(db, document)
    except ProcessingJobConflict as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="A processing job is already active for this document.") from exc
    is_async = CELERY_ENABLED and not password
    if is_async:
        document.status = "QUEUED"
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="A processing job is already active for this document.") from exc
    if is_async:
        dispatch_job(job.id)
        return document_to_dict(document)
    execute_processing_job(job.id, password=password)
    db.refresh(document)
    return document_to_dict(document)


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str, user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    try:
        document = _get_document(db, document_id, user)
    except HTTPException as exc:
        if exc.status_code != 404:
            raise
        deletion_query = select(DocumentDeletion).where(
            DocumentDeletion.document_id == document_id
        )
        if AUTH_ENABLED:
            deletion_query = deletion_query.where(
                DocumentDeletion.owner_id == (user.id if user else None)
            )
        deletion = db.scalar(deletion_query)
        if deletion is None:
            raise
        cleanup = process_document_deletion(document_id, force=True)
        if cleanup["status"] == "COMPLETED":
            return {"deleted": document_id, "vectors_deleted": True}
        return JSONResponse(
            status_code=202,
            content={"deleted": document_id, "cleanup_status": cleanup["status"]},
        )

    try:
        begin_document_deletion(db, document)
        db.commit()
    except DocumentDeletionConflict as exc:
        db.rollback()
        _restore_graph_after_rollback(db, document_id)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except IntegrityError as exc:
        db.rollback()
        _restore_graph_after_rollback(db, document_id)
        existing = db.get(DocumentDeletion, document_id)
        if existing is not None and (
            not AUTH_ENABLED or existing.owner_id == (user.id if user else None)
        ):
            cleanup = process_document_deletion(document_id, force=True)
            if cleanup["status"] == "COMPLETED":
                return {"deleted": document_id, "vectors_deleted": True}
            return JSONResponse(
                status_code=202,
                content={"deleted": document_id, "cleanup_status": cleanup["status"]},
            )
        raise HTTPException(
            status_code=503,
            detail="The document deletion request could not be recorded.",
        ) from exc
    except Exception as exc:
        db.rollback()
        _restore_graph_after_rollback(db, document_id)
        logger.error(
            "Could not persist document deletion request for %s (%s).",
            document_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="The document deletion request could not be recorded.",
        ) from exc

    cleanup = process_document_deletion(document_id)
    if cleanup["status"] == "COMPLETED":
        return {"deleted": document_id, "vectors_deleted": True}
    return JSONResponse(
        status_code=202,
        content={"deleted": document_id, "cleanup_status": cleanup["status"]},
    )


@app.get("/api/chat/conversations")
def list_chat_conversations(
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    statement = _chat_conversation_filter(
        select(ChatConversation).order_by(
            ChatConversation.updated_at.desc(),
            ChatConversation.created_at.desc(),
        ),
        user,
    )
    conversations = db.scalars(statement).all()
    ids = [conversation.id for conversation in conversations]
    counts = {}
    previews = {}
    if ids:
        counts = dict(db.execute(
            select(ChatMessage.conversation_id, func.count(ChatMessage.id))
            .join(ChatConversation, ChatMessage.conversation_id == ChatConversation.id)
            .where(
                ChatConversation.id.in_(ids),
                ChatMessage.owner_id == ChatConversation.owner_id,
            )
            .group_by(ChatMessage.conversation_id)
        ).all())
        ranked_messages = select(
            ChatMessage.conversation_id.label("conversation_id"),
            ChatMessage.question.label("question"),
            func.row_number().over(
                partition_by=ChatMessage.conversation_id,
                order_by=(ChatMessage.created_at.desc(), ChatMessage.id.desc()),
            ).label("message_rank"),
        ).join(
            ChatConversation,
            ChatConversation.id == ChatMessage.conversation_id,
        ).where(
            ChatConversation.id.in_(ids),
            ChatMessage.owner_id == ChatConversation.owner_id,
        ).subquery()
        previews = dict(db.execute(
            select(ranked_messages.c.conversation_id, ranked_messages.c.question)
            .where(ranked_messages.c.message_rank == 1)
        ).all())
    return [
        {
            "id": conversation.id,
            "title": conversation.title,
            "created_at": conversation.created_at,
            "updated_at": conversation.updated_at,
            "message_count": counts.get(conversation.id, 0),
            "preview": (previews.get(conversation.id) or "")[:240],
        }
        for conversation in conversations
    ]


@app.post("/api/chat/conversations", status_code=201)
def create_chat_conversation(
    payload: ChatConversationCreate,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    owner_id = _conversation_owner_id(user)
    conversation = ChatConversation(
        id=str(uuid4()),
        owner_id=owner_id,
        title=payload.title,
    )
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return {
        "id": conversation.id,
        "title": conversation.title,
        "created_at": conversation.created_at,
        "updated_at": conversation.updated_at,
        "message_count": 0,
    }


@app.get("/api/chat/conversations/{conversation_id}/messages")
def get_chat_conversation_messages(
    conversation_id: str,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    conversation = _get_chat_conversation(db, conversation_id, user)
    turns = db.scalars(
        select(ChatMessage)
        .where(
            ChatMessage.conversation_id == conversation_id,
            ChatMessage.owner_id == conversation.owner_id,
        )
        .order_by(ChatMessage.created_at, ChatMessage.id)
    ).all()
    messages = []
    for turn in turns:
        answer_type = _chat_answer_type(turn.generation_mode)
        messages.extend([
            {
                "id": f"{turn.id}:user",
                "turn_id": turn.id,
                "role": "user",
                "content": turn.question,
                "created_at": turn.created_at,
            },
            {
                "id": f"{turn.id}:assistant",
                "turn_id": turn.id,
                "role": "assistant",
                "content": turn.answer,
                "generation_mode": turn.generation_mode,
                "answer_type": answer_type,
                "answer_label": _chat_answer_label(answer_type),
                "sources": turn.sources,
                "created_at": turn.created_at,
            },
        ])
    return messages


@app.patch("/api/chat/conversations/{conversation_id}")
def rename_chat_conversation(
    conversation_id: str,
    payload: ChatConversationRename,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    conversation = _get_chat_conversation(db, conversation_id, user)
    conversation.title = payload.title
    conversation.updated_at = utc_now()
    db.commit()
    return {"id": conversation.id, "title": conversation.title, "updated_at": conversation.updated_at}


@app.delete("/api/chat/conversations/{conversation_id}")
def delete_chat_conversation(
    conversation_id: str,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    conversation = _get_chat_conversation(db, conversation_id, user)
    db.execute(delete(ChatMessage).where(ChatMessage.conversation_id == conversation_id))
    db.delete(conversation)
    db.commit()
    return {"deleted": conversation_id}


@app.post("/api/chat")
def chat(req: ChatRequest, user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    owner_id = _conversation_owner_id(user)
    conversation = (
        _get_chat_conversation(db, req.conversation_id, user)
        if req.conversation_id
        else ChatConversation(
            id=str(uuid4()),
            owner_id=owner_id,
            title=_conversation_title(req.question),
        )
    )
    if not req.conversation_id:
        db.add(conversation)
        db.flush()
    answer_chunks = []
    try:
        use_general_knowledge = req.answer_mode == "general" or (
            req.answer_mode == "auto" and not is_document_specific_question(req.question)
        )
        if use_general_knowledge:
            answer, mode = generate_general_answer(req.question)
        else:
            chunks = chunks_for_owner(db, user.id if user else None, req.document_ids)
            effective_min_score = max(req.min_score, CHAT_MIN_RELEVANCE_SCORE)
            filename_reference = _mentions_document_filename(req.question)
            if filename_reference:
                mentioned_names = {
                    chunk["filename"].casefold()
                    for chunk in chunks
                    if chunk.get("filename")
                    and chunk["filename"].casefold() in req.question.casefold()
                }
                chunks = [
                    chunk for chunk in chunks
                    if chunk.get("filename", "").casefold() in mentioned_names
                ]

            whole_document_summary = (
                filename_reference
                and bool(chunks)
                and _is_document_summary_question(req.question)
            )
            if whole_document_summary:
                answer_chunks = chunks
                context_limit = req.max_context_chars
                if context_limit is None:
                    estimated_context_chars = sum(
                        len(chunk["text"])
                        + len(chunk["filename"])
                        + len(chunk["id"])
                        + 160
                        for chunk in answer_chunks
                    )
                    context_limit = min(
                        50000,
                        max(RAG_MAX_CONTEXT_CHARS, estimated_context_chars),
                    )
                answer, mode = generate_answer(
                    req.question,
                    answer_chunks,
                    effective_min_score,
                    context_limit,
                    require_provider=True,
                )
            else:
                chunks = retriever.search(
                    req.question,
                    req.top_k,
                    chunks=chunks,
                    document_ids=req.document_ids,
                    owner_id=user.id if user else "public",
                )
                answer_chunks = [
                    chunk for chunk in chunks
                    if chunk.get("score", 0.0) >= effective_min_score
                ]
            if answer_chunks:
                if not whole_document_summary:
                    answer, mode = generate_answer(
                        req.question,
                        answer_chunks,
                        effective_min_score,
                        req.max_context_chars,
                        require_provider=True,
                    )
            else:
                answer, mode = INSUFFICIENT_EVIDENCE_ANSWER, "insufficient_context"
    except ProviderError as exc:
        db.rollback()
        detail: dict[str, object] = {"code": exc.code, "message": str(exc)}
        if exc.metadata:
            detail["diagnostics"] = exc.metadata
        raise HTTPException(status_code=503, detail=detail)
    answer_type = _chat_answer_type(mode)
    sources = [
        {
            "source_id": f"S{index}",
            "document_id": chunk["document_id"],
            "chunk_id": chunk["id"],
            "filename": chunk["filename"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"][:500],
            "score": chunk.get("score"),
        }
        for index, chunk in enumerate(answer_chunks, start=1)
    ] if answer_type == "document_grounded" else []
    message = ChatMessage(
        id=str(uuid4()),
        owner_id=conversation.owner_id,
        conversation_id=conversation.id,
        question=req.question,
        answer=answer,
        generation_mode=mode,
        sources=sources,
    )
    if not db.scalar(
        select(func.count(ChatMessage.id)).where(ChatMessage.conversation_id == conversation.id)
    ):
        conversation.title = _conversation_title(req.question)
    conversation.updated_at = utc_now()
    db.add(message)
    db.commit()
    return {
        "id": message.id,
        "answer": answer,
        "generation_mode": mode,
        "answer_type": answer_type,
        "answer_label": _chat_answer_label(answer_type),
        "sources": sources,
        "conversation_id": conversation.id,
        "conversation_title": conversation.title,
        "conversation_updated_at": conversation.updated_at,
    }


@app.get("/api/chat/history")
def chat_history(user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    statement = select(ChatMessage).order_by(ChatMessage.created_at.desc()).limit(100)
    if AUTH_ENABLED:
        statement = statement.where(ChatMessage.owner_id == (user.id if user else None))
    history = db.scalars(statement).all()
    return [
        {
            "id": item.id,
            "conversation_id": item.conversation_id,
            "question": item.question,
            "answer": item.answer,
            "generation_mode": item.generation_mode,
            "answer_type": _chat_answer_type(item.generation_mode),
            "answer_label": _chat_answer_label(_chat_answer_type(item.generation_mode)),
            "sources": item.sources,
            "created_at": item.created_at,
        }
        for item in history
    ]


@app.get("/api/graph")
def graph(user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    scoped_graph = _document_graph(db, user)
    return {
        "nodes": [{"id": node, **data} for node, data in scoped_graph.nodes(data=True)],
        "edges": [{"source": source, "target": target, **data} for source, target, data in scoped_graph.edges(data=True)],
    }


@app.post("/api/graph/query")
def graph_query(req: GraphQuery, user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    scoped_graph = _document_graph(db, user)
    if req.target:
        return shortest_path(req.entity, req.target, graph=scoped_graph)
    if req.algorithm.lower() not in {"bfs", "dfs"}:
        raise HTTPException(status_code=400, detail="algorithm must be bfs or dfs")
    return traverse(req.entity, req.depth, req.algorithm, graph=scoped_graph)


def _golden_example_row(
    payload: EvaluationExample,
    owner_id: str | None,
    dataset_version_id: str,
    dataset_version: str,
    position: int,
) -> GoldenExample:
    return GoldenExample(
        id=str(uuid4()),
        owner_id=owner_id,
        dataset_version_id=dataset_version_id,
        question=payload.question,
        expected_answer=payload.expected_answer,
        expected_keywords=payload.expected_keywords,
        expected_entities=payload.expected_entities,
        expected_extracted_entities=[
            entity.model_dump() for entity in payload.expected_extracted_entities
        ],
        expected_relationships=[
            relationship.model_dump() for relationship in payload.expected_relationships
        ],
        relevant_document_ids=payload.relevant_document_ids,
        relevant_chunk_ids=payload.relevant_chunk_ids,
        extraction_text=payload.extraction_text,
        evaluate_extraction=payload.evaluate_extraction,
        dataset_version=dataset_version,
        top_k=payload.top_k,
        min_score=payload.min_score,
        position=position,
    )


def _set_golden_example(
    item: GoldenExample,
    payload: EvaluationExample,
    dataset_version: str,
) -> None:
    item.question = payload.question
    item.expected_answer = payload.expected_answer
    item.expected_keywords = payload.expected_keywords
    item.expected_entities = payload.expected_entities
    item.expected_extracted_entities = [
        entity.model_dump() for entity in payload.expected_extracted_entities
    ]
    item.expected_relationships = [
        relationship.model_dump() for relationship in payload.expected_relationships
    ]
    item.relevant_document_ids = payload.relevant_document_ids
    item.relevant_chunk_ids = payload.relevant_chunk_ids
    item.extraction_text = payload.extraction_text
    item.evaluate_extraction = payload.evaluate_extraction
    item.dataset_version = dataset_version
    item.top_k = payload.top_k
    item.min_score = payload.min_score
    item.updated_at = utc_now()


def _load_golden_version_chunks(
    db: Session,
    user: User | None,
    chunk_ids: list[str],
) -> list[dict]:
    owner_id, _scope_key = _golden_owner_scope(user)
    chunks_by_id = {
        chunk["id"]: chunk
        for chunk in chunks_for_owner(db, owner_id)
    }
    missing = [chunk_id for chunk_id in chunk_ids if chunk_id not in chunks_by_id]
    if missing:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "invalid_dataset",
                "message": "Chunk IDs must belong to the authenticated user's corpus.",
                "missing_chunk_ids": missing,
            },
        )
    return [chunks_by_id[chunk_id] for chunk_id in chunk_ids]


def _normalize_golden_version(
    dataset_id: str,
    version: str,
    schema_version: int,
    chunks: list[dict],
    examples: list[EvaluationExample],
) -> VersionedGoldenDataset:
    return VersionedGoldenDataset(
        dataset_id=dataset_id,
        version=version,
        schema_version=schema_version,
        chunks=chunks,
        examples=[item.model_dump() for item in examples],
    )


def _golden_validation_error(exc: ValidationError) -> HTTPException:
    errors = [
        {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
        for error in exc.errors()
    ]
    return HTTPException(
        status_code=422,
        detail={"code": "invalid_dataset", "errors": errors},
    )


def _evaluation_provider_opt_in(
    value: Literal["true", "false"] = Header(
        default="false",
        alias="X-Evaluation-Provider-Opt-In",
    ),
) -> bool:
    return value == "true"


@app.post("/api/evaluation/datasets", status_code=201)
def create_golden_dataset(
    payload: GoldenDatasetCreate,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    owner_id, scope_key = _golden_owner_scope(user)
    dataset = GoldenDataset(
        id=str(uuid4()),
        owner_id=owner_id,
        scope_key=scope_key,
        name=payload.name,
        legacy=False,
    )
    db.add(dataset)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="A dataset with this name already exists.",
        ) from exc
    return _golden_dataset_to_dict(dataset)


@app.get("/api/evaluation/datasets")
def list_golden_datasets(
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    _owner_id, scope_key = _golden_owner_scope(user)
    datasets = list(db.scalars(
        select(GoldenDataset)
        .where(GoldenDataset.scope_key == scope_key)
        .order_by(GoldenDataset.name, GoldenDataset.id)
    ).all())
    return [
        _golden_dataset_to_dict(dataset)
        | {"version_count": len(dataset.versions)}
        for dataset in datasets
    ]


@app.get("/api/evaluation/datasets/{dataset_id}")
def get_golden_dataset(
    dataset_id: str,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    dataset = _golden_dataset_for_owner(db, dataset_id, user)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Golden dataset not found.")
    versions = sorted(dataset.versions, key=lambda item: (item.version, item.id))
    return _golden_dataset_to_dict(dataset) | {
        "versions": [
            {
                "version": version.version,
                "schema_version": version.schema_version,
                "status": version.status,
                "corpus_mode": version.corpus_mode,
                "published_at": version.published_at,
                "created_at": version.created_at,
                "updated_at": version.updated_at,
                "example_count": db.scalar(
                    select(func.count(GoldenExample.id)).where(
                        GoldenExample.dataset_version_id == version.id
                    )
                ),
                "chunk_count": db.scalar(
                    select(func.count(GoldenDatasetChunk.chunk_id)).where(
                        GoldenDatasetChunk.dataset_version_id == version.id
                    )
                ),
            }
            for version in versions
        ]
    }


@app.patch("/api/evaluation/datasets/{dataset_id}")
def update_golden_dataset(
    dataset_id: str,
    payload: GoldenDatasetUpdate,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    dataset = _golden_dataset_for_owner(db, dataset_id, user)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Golden dataset not found.")
    dataset.name = payload.name
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="A dataset with this name already exists.",
        ) from exc
    return _golden_dataset_to_dict(dataset)


@app.delete("/api/evaluation/datasets/{dataset_id}")
def delete_golden_dataset(
    dataset_id: str,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    dataset = _golden_dataset_for_owner(db, dataset_id, user)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Golden dataset not found.")
    db.delete(dataset)
    db.commit()
    return {"deleted": dataset_id}


@app.post("/api/evaluation/datasets/{dataset_id}/versions", status_code=201)
def create_golden_dataset_version(
    dataset_id: str,
    payload: GoldenDatasetVersionCreate,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    dataset = _golden_dataset_for_owner(db, dataset_id, user)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Golden dataset not found.")
    if db.scalar(
        select(GoldenDatasetVersion).where(
            GoldenDatasetVersion.dataset_id == dataset_id,
            GoldenDatasetVersion.version == payload.version,
        )
    ) is not None:
        raise HTTPException(status_code=409, detail="Dataset version already exists.")

    owner_id, _scope_key = _golden_owner_scope(user)
    chunks = _load_golden_version_chunks(db, user, payload.chunk_ids)
    try:
        normalized = _normalize_golden_version(
            dataset_id,
            payload.version,
            payload.schema_version,
            chunks,
            payload.examples,
        )
    except ValidationError as exc:
        raise _golden_validation_error(exc) from exc

    version = GoldenDatasetVersion(
        id=str(uuid4()),
        dataset_id=dataset_id,
        version=payload.version,
        schema_version=payload.schema_version,
        status="draft",
        corpus_mode="explicit",
    )
    try:
        db.add(version)
        db.flush()
        db.add_all([
            GoldenDatasetChunk(
                dataset_version_id=version.id,
                chunk_id=chunk.id,
                owner_id=owner_id,
            )
            for chunk in normalized.chunks
        ])
        rows = [
            _golden_example_row(
                item,
                owner_id,
                version.id,
                payload.version,
                position,
            )
            for position, item in enumerate(normalized.examples)
        ]
        db.add_all(rows)
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Dataset version already exists.",
        ) from exc
    return _golden_version_to_dict(
        version,
        rows,
        [item.model_dump() for item in normalized.chunks],
    )


@app.get("/api/evaluation/datasets/{dataset_id}/versions")
def list_golden_dataset_versions(
    dataset_id: str,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    dataset = _golden_dataset_for_owner(db, dataset_id, user)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Golden dataset not found.")
    versions = list(db.scalars(
        select(GoldenDatasetVersion)
        .where(GoldenDatasetVersion.dataset_id == dataset_id)
        .order_by(GoldenDatasetVersion.version)
    ).all())
    return [
        {
            "version": version.version,
            "schema_version": version.schema_version,
            "status": version.status,
            "corpus_mode": version.corpus_mode,
            "published_at": version.published_at,
            "created_at": version.created_at,
            "updated_at": version.updated_at,
            "example_count": db.scalar(
                select(func.count(GoldenExample.id)).where(
                    GoldenExample.dataset_version_id == version.id
                )
            ),
            "chunk_count": db.scalar(
                select(func.count(GoldenDatasetChunk.chunk_id)).where(
                    GoldenDatasetChunk.dataset_version_id == version.id
                )
            ),
        }
        for version in versions
    ]


@app.get("/api/evaluation/datasets/{dataset_id}/versions/{version}")
def get_golden_dataset_version(
    dataset_id: str,
    version: str,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    dataset_version = _golden_version_for_owner(db, dataset_id, version, user)
    if dataset_version is None:
        raise HTTPException(status_code=404, detail="Golden dataset version not found.")
    owner_id, _scope_key = _golden_owner_scope(user)
    return _golden_version_to_dict(
        dataset_version,
        _golden_examples_for_version(db, dataset_version.id),
        _golden_version_chunks(db, dataset_version, owner_id),
    )


@app.post("/api/evaluation/datasets/{dataset_id}/versions/{version}/publish")
def publish_golden_dataset_version(
    dataset_id: str,
    version: str,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    dataset_version = _golden_version_for_owner(db, dataset_id, version, user)
    if dataset_version is None:
        raise HTTPException(status_code=404, detail="Golden dataset version not found.")
    if dataset_version.status == "draft":
        dataset_version.status = "published"
        dataset_version.published_at = utc_now()
        db.commit()
    return _golden_version_to_dict(
        dataset_version,
        _golden_examples_for_version(db, dataset_version.id),
        _golden_version_chunks(db, dataset_version, user.id if user else None),
    )


@app.delete("/api/evaluation/datasets/{dataset_id}/versions/{version}")
def delete_golden_dataset_version(
    dataset_id: str,
    version: str,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    dataset_version = _golden_version_for_owner(db, dataset_id, version, user)
    if dataset_version is None:
        raise HTTPException(status_code=404, detail="Golden dataset version not found.")
    if dataset_version.status == "published":
        raise HTTPException(
            status_code=409,
            detail="Published dataset versions cannot be deleted.",
        )
    db.delete(dataset_version)
    db.commit()
    return {"deleted": version}


@app.post(
    "/api/evaluation/datasets/{dataset_id}/versions/{version}/examples",
    status_code=201,
)
def create_golden_dataset_example(
    dataset_id: str,
    version: str,
    payload: EvaluationExample,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    dataset_version = _golden_version_for_owner(db, dataset_id, version, user)
    if dataset_version is None:
        raise HTTPException(status_code=404, detail="Golden dataset version not found.")
    if dataset_version.status == "published":
        raise HTTPException(status_code=409, detail="Published dataset versions are immutable.")
    owner_id, _scope_key = _golden_owner_scope(user)
    chunks = _golden_version_chunks(db, dataset_version, owner_id)
    examples = _golden_examples_for_version(db, dataset_version.id)
    candidate_examples = [_golden_example_input(item) for item in examples] + [payload]
    try:
        _normalize_golden_version(
            dataset_id,
            version,
            dataset_version.schema_version,
            chunks,
            candidate_examples,
        )
    except ValidationError as exc:
        raise _golden_validation_error(exc) from exc
    position = max((item.position for item in examples), default=-1) + 1
    row = _golden_example_row(
        payload,
        owner_id,
        dataset_version.id,
        version,
        position,
    )
    db.add(row)
    db.commit()
    return _golden_example_to_dict(row)


@app.patch(
    "/api/evaluation/datasets/{dataset_id}/versions/{version}/examples/{example_id}"
)
def update_golden_dataset_example(
    dataset_id: str,
    version: str,
    example_id: str,
    payload: EvaluationExample,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    dataset_version = _golden_version_for_owner(db, dataset_id, version, user)
    if dataset_version is None:
        raise HTTPException(status_code=404, detail="Golden dataset version not found.")
    if dataset_version.status == "published":
        raise HTTPException(status_code=409, detail="Published dataset versions are immutable.")
    item = db.scalar(
        select(GoldenExample).where(
            GoldenExample.id == example_id,
            GoldenExample.dataset_version_id == dataset_version.id,
        )
    )
    if item is None:
        raise HTTPException(status_code=404, detail="Golden example not found.")
    owner_id, _scope_key = _golden_owner_scope(user)
    chunks = _golden_version_chunks(db, dataset_version, owner_id)
    examples = _golden_examples_for_version(db, dataset_version.id)
    candidate_examples = [
        payload if existing.id == example_id else _golden_example_input(existing)
        for existing in examples
    ]
    try:
        _normalize_golden_version(
            dataset_id,
            version,
            dataset_version.schema_version,
            chunks,
            candidate_examples,
        )
    except ValidationError as exc:
        raise _golden_validation_error(exc) from exc
    _set_golden_example(item, payload, version)
    db.commit()
    return _golden_example_to_dict(item)


@app.delete(
    "/api/evaluation/datasets/{dataset_id}/versions/{version}/examples/{example_id}"
)
def delete_golden_dataset_example(
    dataset_id: str,
    version: str,
    example_id: str,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    dataset_version = _golden_version_for_owner(db, dataset_id, version, user)
    if dataset_version is None:
        raise HTTPException(status_code=404, detail="Golden dataset version not found.")
    if dataset_version.status == "published":
        raise HTTPException(status_code=409, detail="Published dataset versions are immutable.")
    item = db.scalar(
        select(GoldenExample).where(
            GoldenExample.id == example_id,
            GoldenExample.dataset_version_id == dataset_version.id,
        )
    )
    if item is None:
        raise HTTPException(status_code=404, detail="Golden example not found.")
    db.delete(item)
    db.commit()
    return {"deleted": example_id}


@app.post(
    "/api/evaluation/datasets/{dataset_id}/versions/{version}/run"
)
def run_golden_dataset_version(
    dataset_id: str,
    version: str,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
    provider_opt_in: bool = Depends(_evaluation_provider_opt_in),
):
    from .evaluation import run_evaluation

    dataset = _golden_dataset_for_owner(db, dataset_id, user)
    dataset_version = _golden_version_for_owner(db, dataset_id, version, user)
    if dataset is None or dataset_version is None:
        raise HTTPException(status_code=404, detail="Golden dataset version not found.")
    owner_id, _scope_key = _golden_owner_scope(user)
    chunks = _golden_version_chunks(db, dataset_version, owner_id)
    examples = _golden_examples_for_version(db, dataset_version.id)
    try:
        normalized = _normalize_golden_version(
            dataset_id,
            version,
            dataset_version.schema_version,
            chunks,
            [
                _golden_example_input(item)
                for item in examples
            ],
        )
    except ValidationError as exc:
        raise _golden_validation_error(exc) from exc
    return _run_and_store_evaluation(
        [item.model_dump() for item in normalized.examples],
        user,
        db,
        run_evaluation,
        dataset_version=f"{dataset_id}@{version}",
        dataset_chunks=chunks,
        use_provider=provider_opt_in,
        dataset_id=dataset_id,
        dataset_name=dataset.name,
        schema_version=dataset_version.schema_version,
        dataset_version_id=dataset_version.id,
    )


@app.post("/api/evaluation/run")
def evaluation(
    req: EvaluationRequest | VersionedGoldenDataset,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
    provider_opt_in: bool = Depends(_evaluation_provider_opt_in),
):
    from .evaluation import run_evaluation

    if isinstance(req, EvaluationRequest):
        examples = [item.model_dump() for item in req.dataset]
        supplied_chunks = req.chunks is not None
        validation_chunks = (
            [chunk.model_dump() for chunk in req.chunks]
            if supplied_chunks
            else chunks_for_owner(db, user.id if user else None)
        )
        dataset_id = "api-evaluation"
        version = req.dataset_version
        result_dataset_version = req.dataset_version
        run_chunks = validation_chunks if supplied_chunks else None
    else:
        examples = [item.model_dump() for item in req.examples]
        validation_chunks = [chunk.model_dump() for chunk in req.chunks]
        dataset_id = req.dataset_id
        version = req.version
        result_dataset_version = f"{req.dataset_id}@{req.version}"
        run_chunks = validation_chunks

    try:
        normalized = VersionedGoldenDataset(
            dataset_id=dataset_id,
            version=version,
            schema_version=1,
            chunks=validation_chunks,
            examples=examples,
        )
        return _run_and_store_evaluation(
            [item.model_dump() for item in normalized.examples],
            user,
            db,
            run_evaluation,
            dataset_version=result_dataset_version,
            dataset_chunks=run_chunks,
            use_provider=provider_opt_in,
            dataset_id=dataset_id,
            schema_version=1,
        )
    except ValidationError as exc:
        errors = [
            {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_dataset", "errors": errors},
        ) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=503, detail={"code": exc.code, "message": str(exc)})


def _run_and_store_evaluation(
    dataset: list[dict],
    user: User | None,
    db: Session,
    evaluator,
    dataset_version: str,
    dataset_chunks: list[dict] | None = None,
    use_provider: bool = False,
    dataset_id: str | None = None,
    dataset_name: str | None = None,
    schema_version: int | None = None,
    dataset_version_id: str | None = None,
):
    all_chunks = (
        dataset_chunks
        if dataset_chunks is not None
        else chunks_for_owner(db, user.id if user else None)
    )
    result = evaluator(
        dataset,
        chunks=all_chunks,
        owner_id=None if dataset_chunks is not None else (user.id if user else None),
        dataset_version=dataset_version,
        use_provider=use_provider,
    )
    record = EvaluationRun(
        id=str(uuid4()), owner_id=user.id if user else None,
        metrics=result["metrics"], results=result["results"],
        methodology=result["metrics"].get("methodology", "token_set_overlap"),
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        schema_version=schema_version,
        dataset_version_id=dataset_version_id,
    )
    db.add(record)
    db.commit()
    result["id"] = record.id
    return result


@app.post("/api/evaluation/run-golden")
def evaluate_saved_golden_dataset(
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
    provider_opt_in: bool = Depends(_evaluation_provider_opt_in),
):
    from .evaluation import run_evaluation

    statement = select(GoldenExample).order_by(GoldenExample.created_at)
    if AUTH_ENABLED:
        statement = statement.where(GoldenExample.owner_id == (user.id if user else None))
    examples = db.scalars(statement).all()
    if not examples:
        raise HTTPException(status_code=422, detail="No saved golden examples are available.")
    versions = {item.dataset_version for item in examples}
    if len(versions) != 1:
        raise HTTPException(
            status_code=422,
            detail="Saved examples from different dataset versions must be evaluated separately.",
        )
    saved_version = next(iter(versions))
    dataset = [{
        "question": item.question,
        "expected_answer": item.expected_answer,
        "expected_keywords": item.expected_keywords,
        "expected_entities": item.expected_entities,
        "expected_extracted_entities": item.expected_extracted_entities,
        "expected_relationships": item.expected_relationships,
        "relevant_document_ids": item.relevant_document_ids,
        "relevant_chunk_ids": item.relevant_chunk_ids,
        "extraction_text": item.extraction_text,
        "evaluate_extraction": item.evaluate_extraction,
        "top_k": item.top_k,
        "min_score": item.min_score,
    } for item in examples]
    try:
        normalized = VersionedGoldenDataset(
            dataset_id="saved-examples",
            version=saved_version,
            schema_version=1,
            chunks=chunks_for_owner(db, user.id if user else None),
            examples=dataset,
        )
        return _run_and_store_evaluation(
            [item.model_dump() for item in normalized.examples],
            user,
            db,
            run_evaluation,
            dataset_version=f"saved-examples/{saved_version}",
            use_provider=provider_opt_in,
        )
    except ValidationError as exc:
        errors = [
            {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_dataset", "errors": errors},
        ) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=503, detail={"code": exc.code, "message": str(exc)})


@app.get("/api/evaluation/metrics")
def metrics(user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    statement = select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(1)
    if AUTH_ENABLED:
        statement = statement.where(EvaluationRun.owner_id == (user.id if user else None))
    latest = db.scalar(statement)
    return latest.metrics if latest else {"message": "Run an evaluation dataset to calculate metrics."}


@app.get("/api/dashboard/activity")
def dashboard_activity(
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
):
    owner_id = user.id if user else None
    activity: list[dict] = []

    document_statement = select(Document).order_by(Document.created_at.desc()).limit(10)
    if AUTH_ENABLED:
        document_statement = document_statement.where(Document.owner_id == owner_id)
    for item in db.scalars(document_statement).all():
        activity.append({
            "id": item.id,
            "type": "document",
            "title": item.filename,
            "status": item.status,
            "created_at": item.created_at,
        })

    message_statement = select(ChatMessage).order_by(ChatMessage.created_at.desc()).limit(10)
    if AUTH_ENABLED:
        message_statement = message_statement.where(ChatMessage.owner_id == owner_id)
    for item in db.scalars(message_statement).all():
        activity.append({
            "id": item.id,
            "type": "chat",
            "title": item.question,
            "status": item.generation_mode,
            "created_at": item.created_at,
        })

    evaluation_statement = select(EvaluationRun).order_by(
        EvaluationRun.created_at.desc()
    ).limit(10)
    if AUTH_ENABLED:
        evaluation_statement = evaluation_statement.where(EvaluationRun.owner_id == owner_id)
    for item in db.scalars(evaluation_statement).all():
        activity.append({
            "id": item.id,
            "type": "evaluation",
            "title": item.dataset_name or item.dataset_version or item.methodology,
            "status": "COMPLETED",
            "created_at": item.created_at,
        })

    workflow_statement = select(WorkflowRun).order_by(
        WorkflowRun.created_at.desc()
    ).limit(10)
    if AUTH_ENABLED:
        workflow_statement = workflow_statement.where(WorkflowRun.owner_id == owner_id)
    for item in db.scalars(workflow_statement).all():
        activity.append({
            "id": item.id,
            "type": "workflow",
            "title": item.question,
            "status": item.status,
            "created_at": item.created_at,
        })

    activity.sort(
        key=lambda item: (item["created_at"], item["id"]),
        reverse=True,
    )
    return activity[:10]


@app.get("/api/evaluation/history")
def evaluation_history(user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    statement = select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(50)
    if AUTH_ENABLED:
        statement = statement.where(EvaluationRun.owner_id == (user.id if user else None))
    return [
        {
            "id": item.id,
            "metrics": item.metrics,
            "methodology": item.methodology,
            "dataset_id": item.dataset_id,
            "dataset_name": item.dataset_name,
            "dataset_version": item.dataset_version,
            "schema_version": item.schema_version,
            "dataset_version_id": item.dataset_version_id,
            "created_at": item.created_at,
        }
        for item in db.scalars(statement).all()
    ]


@app.get("/api/evaluation/golden")
def list_golden_examples(user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    statement = select(GoldenExample).order_by(GoldenExample.created_at.desc())
    if AUTH_ENABLED:
        statement = statement.where(GoldenExample.owner_id == (user.id if user else None))
    return [
        {"id": item.id, "question": item.question, "expected_answer": item.expected_answer,
         "expected_keywords": item.expected_keywords, "expected_entities": item.expected_entities,
         "expected_extracted_entities": item.expected_extracted_entities,
         "expected_relationships": item.expected_relationships,
         "relevant_document_ids": item.relevant_document_ids,
         "relevant_chunk_ids": item.relevant_chunk_ids,
         "extraction_text": item.extraction_text,
         "evaluate_extraction": item.evaluate_extraction,
         "dataset_version": item.dataset_version,
         "top_k": item.top_k,
         "min_score": item.min_score}
        for item in db.scalars(statement).all()
    ]


@app.post("/api/evaluation/golden", status_code=201)
def save_golden_examples(payload: list[GoldenExampleInput], user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    if not payload or len(payload) > 100:
        raise HTTPException(status_code=422, detail="Submit between 1 and 100 examples.")
    rows = [
        GoldenExample(
            id=str(uuid4()), owner_id=user.id if user else None, question=item.question,
            expected_answer=item.expected_answer, expected_keywords=item.expected_keywords,
            expected_entities=item.expected_entities,
            expected_extracted_entities=[entity.model_dump() for entity in item.expected_extracted_entities],
            expected_relationships=[relationship.model_dump() for relationship in item.expected_relationships],
            relevant_document_ids=item.relevant_document_ids,
            relevant_chunk_ids=item.relevant_chunk_ids,
            extraction_text=item.extraction_text,
            evaluate_extraction=item.evaluate_extraction,
            dataset_version=item.dataset_version,
            top_k=item.top_k,
            min_score=item.min_score,
        )
        for item in payload
    ]
    db.add_all(rows)
    db.commit()
    return {"created": len(rows), "ids": [row.id for row in rows]}


@app.delete("/api/evaluation/golden/{example_id}")
def delete_golden_example(example_id: str, user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    statement = select(GoldenExample).where(GoldenExample.id == example_id)
    if AUTH_ENABLED:
        statement = statement.where(GoldenExample.owner_id == (user.id if user else None))
    item = db.scalar(statement)
    if item is None:
        raise HTTPException(status_code=404, detail="Golden example not found.")
    db.delete(item)
    db.commit()
    return {"deleted": example_id}


@app.post("/api/evaluation/human", status_code=201)
def human_evaluation(payload: HumanEvaluationRequest, user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    if payload.evaluation_run_id is not None:
        evaluation_run = db.get(EvaluationRun, payload.evaluation_run_id)
        if evaluation_run is None or (
            AUTH_ENABLED and evaluation_run.owner_id != (user.id if user else None)
        ):
            raise HTTPException(status_code=404, detail="Evaluation run not found.")

    record = HumanEvaluation(
        id=str(uuid4()), evaluation_run_id=payload.evaluation_run_id,
        evaluator_user_id=user.id if user else None, answer_id=payload.answer_id,
        relevance=payload.relevance, faithfulness=payload.faithfulness, comments=payload.comments,
    )
    db.add(record)
    db.commit()
    return {"id": record.id, "status": "recorded"}


@app.get("/api/evaluation/human")
def list_human_evaluations(user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    statement = select(HumanEvaluation).order_by(HumanEvaluation.created_at.desc()).limit(100)
    if AUTH_ENABLED:
        statement = statement.where(HumanEvaluation.evaluator_user_id == (user.id if user else None))
    return [
        {"id": item.id, "evaluation_run_id": item.evaluation_run_id, "answer_id": item.answer_id,
         "relevance": item.relevance, "faithfulness": item.faithfulness, "comments": item.comments,
         "created_at": item.created_at}
        for item in db.scalars(statement).all()
    ]


@app.post("/api/evaluation/judge")
def judge(
    req: ChatRequest,
    user: User | None = Depends(current_user),
    db: Session = Depends(get_db),
    provider_opt_in: bool = Depends(_evaluation_provider_opt_in),
):
    chunks = chunks_for_owner(db, user.id if user else None, req.document_ids)
    chunks = retriever.search(req.question, req.top_k, chunks=chunks, document_ids=req.document_ids, owner_id=user.id if user else "public")
    try:
        answer, mode = generate_answer(
            req.question,
            chunks,
            req.min_score,
            use_provider=provider_opt_in,
        )
    except ProviderError as exc:
        raise HTTPException(status_code=503, detail={"code": exc.code, "message": str(exc)})
    context = "\n".join(chunk["text"] for chunk in chunks)
    judge_result = (
        judge_answer(req.question, answer, context)
        if provider_opt_in
        else {
            "score": None,
            "faithfulness_score": None,
            "relevance_score": None,
            "reason": "LLM judging was skipped because paid-provider opt-in was not supplied.",
            "method": "not_run",
        }
    )
    return {"answer": answer, "judge": judge_result, "mode": mode}


@app.post("/api/workflow/run")
def workflow(req: WorkflowRequest, user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    run = WorkflowRun(
        id=str(uuid4()),
        owner_id=user.id if user else None,
        question=req.question,
        status="PROCESSING",
        heartbeat_at=utc_now(),
    )
    db.add(run)
    db.commit()
    try:
        with workflow_heartbeat(run.id):
            chunks = chunks_for_owner(db, user.id if user else None)
            result = run_workflow(
                req.question,
                req.top_k,
                chunks=chunks,
                owner_id=user.id if user else None,
                min_score=req.min_score,
            )
            completed = db.execute(
                update(WorkflowRun)
                .where(
                    WorkflowRun.id == run.id,
                    WorkflowRun.status == "PROCESSING",
                )
                .values(
                    status="COMPLETED",
                    trace=result["trace"],
                    result=result,
                    heartbeat_at=utc_now(),
                )
                .execution_options(synchronize_session=False)
            ).rowcount
            if completed != 1:
                raise RuntimeError("Workflow run was no longer active at completion.")
            db.commit()
        return result | {"id": run.id}
    except Exception as exc:
        record_workflow_failure(run.id, exc)
        if isinstance(exc, ProviderError):
            raise HTTPException(
                status_code=503,
                detail={"code": exc.code, "message": "Workflow provider request failed."},
            ) from exc
        raise HTTPException(
            status_code=500,
            detail={"code": "workflow_failed", "message": "Workflow execution failed."},
        ) from exc


@app.get("/api/workflow/history")
def workflow_history(user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    statement = select(WorkflowRun).order_by(WorkflowRun.created_at.desc()).limit(50)
    if AUTH_ENABLED:
        statement = statement.where(WorkflowRun.owner_id == (user.id if user else None))
    return [
        {"id": item.id, "question": item.question, "status": item.status, "trace": item.trace,
         "result": item.result, "error": item.error, "error_code": item.error_code,
         "error_type": item.error_type, "created_at": item.created_at}
        for item in db.scalars(statement).all()
    ]
