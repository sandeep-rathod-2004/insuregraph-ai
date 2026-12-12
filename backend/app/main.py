import asyncio
import logging
import os
import re
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import networkx as nx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from redis import Redis
from sqlalchemy import func, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .auth import current_user, ensure_auth_configuration, hash_password, issue_token, verify_password
from .config import (
    APP_NAME, ASYNC_PROCESSING_THRESHOLD_MB, AUTH_ENABLED, CELERY_ENABLED,
    CORS_ORIGINS, DATA_DIR, DATABASE_AUTO_CREATE, DATABASE_URL, MAX_UPLOAD_FILES,
    MAX_UPLOAD_MB, REDIS_URL,
    RATE_LIMIT_PER_MINUTE, JWT_EXPIRE_MINUTES,
)
from .database import SessionLocal, get_db, initialize_database
from .db_models import (
    ChatMessage, Document, DocumentChunk, EvaluationRun, GoldenExample,
    GraphNode, HumanEvaluation, ProcessingJob, User, WorkflowRun,
)
from .document_service import chunks_for_owner, document_to_dict
from .graph_store import remove_document_graph, restore_graph
from .ingestion import ExtractionError
from .knowledge_graph import add_document_graph, shortest_path, traverse
from .llm import generate_answer, generate_structured_extract, judge_answer
from .models import (
    ChatRequest, EvaluationRequest, GoldenExampleInput, GraphQuery,
    HumanEvaluationRequest, LoginRequest, RegisterRequest, WorkflowRequest,
)
from .providers import ProviderError, provider
from .processing_jobs import (
    PROCESSING_RECOVERY_INTERVAL_SECONDS,
    create_processing_job,
    dispatch_job,
    execute_processing_job,
    recover_processing_jobs,
)
from .retrieval import retriever
from .state import state
from .workflow import run_workflow

logger = logging.getLogger("insuregraph.api")
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024


@asynccontextmanager
async def lifespan(application: FastAPI):
    ensure_auth_configuration()
    if DATABASE_URL.startswith("sqlite") and DATABASE_AUTO_CREATE:
        initialize_database()
    with SessionLocal() as db:
        restore_graph(db)
    application.state.rate_buckets = {}
    recovery_task = None
    if CELERY_ENABLED:
        await asyncio.to_thread(recover_processing_jobs)

        async def recovery_loop():
            while True:
                await asyncio.sleep(PROCESSING_RECOVERY_INTERVAL_SECONDS)
                try:
                    await asyncio.to_thread(recover_processing_jobs)
                except Exception:
                    logger.exception("Periodic processing-job recovery failed.")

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
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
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


def _get_document(db: Session, document_id: str, user: User | None) -> Document:
    statement = _owner_filter(select(Document).where(Document.id == document_id), user)
    document = db.scalar(statement)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return document


def _save_source(document_id: str, data: bytes) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="wb", prefix=f"{document_id}-", suffix=".upload", dir=DATA_DIR, delete=False
    )
    try:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
        path = Path(handle.name)
    finally:
        handle.close()
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path.resolve()


def _remove_source(path_string: str | None) -> None:
    if not path_string:
        return
    path = Path(path_string).resolve()
    root = DATA_DIR.resolve()
    if path == root or root not in path.parents:
        logger.error("Refusing to delete document source outside configured data directory.")
        return
    path.unlink(missing_ok=True)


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
    try:
        db.execute(text("SELECT 1"))
        if CELERY_ENABLED:
            redis_client = Redis.from_url(
                REDIS_URL,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            try:
                redis_client.ping()
            finally:
                redis_client.close()
    except Exception as exc:
        logger.warning("Readiness probe failed (%s).", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Service dependencies unavailable.") from exc
    return {"status": "ok"}


@app.get("/api/llm/status")
def llm_status(_user: User | None = Depends(current_user)):
    return provider.status()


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
            source_path = _save_source(document_id, data)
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
            _remove_source(str(source_path) if source_path else None)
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
    path = Path(document.source_path).resolve() if document.source_path else None
    if path is None or not path.is_file() or DATA_DIR.resolve() not in path.parents:
        raise HTTPException(status_code=410, detail="The retained source file is unavailable; upload the document again.")
    if document.status == "QUEUED" and document.task_id:
        job = db.get(ProcessingJob, document.task_id)
        if job is not None and job.status in {"PENDING", "QUEUED", "PROCESSING"}:
            if not password:
                dispatch_job(job.id)
                return document_to_dict(document)
            if job.status == "PROCESSING":
                raise HTTPException(status_code=409, detail="A worker is already processing this document.")
            superseded = db.execute(
                update(ProcessingJob)
                .where(
                    ProcessingJob.id == job.id,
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
    job = create_processing_job(db, document)
    is_async = CELERY_ENABLED and not password
    if is_async:
        document.status = "QUEUED"
    db.commit()
    if is_async:
        dispatch_job(job.id)
        return document_to_dict(document)
    execute_processing_job(job.id, password=password)
    db.refresh(document)
    return document_to_dict(document)


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str, user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    document = _get_document(db, document_id, user)
    source_path = document.source_path
    vectors_deleted = retriever.delete_document(document_id)
    remove_document_graph(db, document_id)
    db.delete(document)
    db.commit()
    state.documents.pop(document_id, None)
    state.chunks[:] = [chunk for chunk in state.chunks if chunk.get("document_id") != document_id]
    _remove_source(source_path)
    return {"deleted": document_id, "vectors_deleted": vectors_deleted}


@app.post("/api/chat")
def chat(req: ChatRequest, user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    chunks = chunks_for_owner(db, user.id if user else None, req.document_ids)
    chunks = retriever.search(
        req.question, req.top_k, chunks=chunks, document_ids=req.document_ids,
        owner_id=user.id if user else "public",
    )
    answer_chunks = [chunk for chunk in chunks if chunk.get("score", 0.0) >= req.min_score]
    try:
        answer, mode = generate_answer(
            req.question,
            answer_chunks,
            req.min_score,
            req.max_context_chars,
        )
    except ProviderError as exc:
        raise HTTPException(status_code=503, detail={"code": exc.code, "message": str(exc)})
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
    ]
    message = ChatMessage(
        id=str(uuid4()),
        owner_id=user.id if user else None,
        question=req.question,
        answer=answer,
        generation_mode=mode,
        sources=sources,
    )
    db.add(message)
    db.commit()
    return {"id": message.id, "answer": answer, "generation_mode": mode, "sources": sources}


@app.get("/api/chat/history")
def chat_history(user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    statement = select(ChatMessage).order_by(ChatMessage.created_at.desc()).limit(100)
    if AUTH_ENABLED:
        statement = statement.where(ChatMessage.owner_id == (user.id if user else None))
    return [
        {"id": item.id, "question": item.question, "answer": item.answer, "generation_mode": item.generation_mode, "sources": item.sources, "created_at": item.created_at}
        for item in db.scalars(statement).all()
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


@app.post("/api/evaluation/run")
def evaluation(req: EvaluationRequest, user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    from .evaluation import run_evaluation

    try:
        return _run_and_store_evaluation(
            [item.model_dump() for item in req.dataset],
            user,
            db,
            run_evaluation,
            dataset_version=req.dataset_version,
            dataset_chunks=[chunk.model_dump() for chunk in req.chunks] if req.chunks is not None else None,
        )
    except ProviderError as exc:
        raise HTTPException(status_code=503, detail={"code": exc.code, "message": str(exc)})


def _run_and_store_evaluation(
    dataset: list[dict],
    user: User | None,
    db: Session,
    evaluator,
    dataset_version: str,
    dataset_chunks: list[dict] | None = None,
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
    )
    record = EvaluationRun(
        id=str(uuid4()), owner_id=user.id if user else None,
        metrics=result["metrics"], results=result["results"],
        methodology=result["metrics"].get("methodology", "token_set_overlap"),
    )
    db.add(record)
    db.commit()
    result["id"] = record.id
    return result


@app.post("/api/evaluation/run-golden")
def evaluate_saved_golden_dataset(user: User | None = Depends(current_user), db: Session = Depends(get_db)):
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
        return _run_and_store_evaluation(
            dataset,
            user,
            db,
            run_evaluation,
            dataset_version=f"saved-examples/{next(iter(versions))}",
        )
    except ProviderError as exc:
        raise HTTPException(status_code=503, detail={"code": exc.code, "message": str(exc)})


@app.get("/api/evaluation/metrics")
def metrics(user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    statement = select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(1)
    if AUTH_ENABLED:
        statement = statement.where(EvaluationRun.owner_id == (user.id if user else None))
    latest = db.scalar(statement)
    return latest.metrics if latest else {"message": "Run an evaluation dataset to calculate metrics."}


@app.get("/api/evaluation/history")
def evaluation_history(user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    statement = select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(50)
    if AUTH_ENABLED:
        statement = statement.where(EvaluationRun.owner_id == (user.id if user else None))
    return [
        {"id": item.id, "metrics": item.metrics, "methodology": item.methodology, "created_at": item.created_at}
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
def judge(req: ChatRequest, user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    chunks = chunks_for_owner(db, user.id if user else None, req.document_ids)
    chunks = retriever.search(req.question, req.top_k, chunks=chunks, document_ids=req.document_ids, owner_id=user.id if user else "public")
    try:
        answer, mode = generate_answer(req.question, chunks, req.min_score)
    except ProviderError as exc:
        raise HTTPException(status_code=503, detail={"code": exc.code, "message": str(exc)})
    context = "\n".join(chunk["text"] for chunk in chunks)
    return {"answer": answer, "judge": judge_answer(req.question, answer, context), "mode": mode}


@app.post("/api/workflow/run")
def workflow(req: WorkflowRequest, user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    run = WorkflowRun(id=str(uuid4()), owner_id=user.id if user else None, question=req.question, status="PROCESSING")
    db.add(run)
    db.commit()
    try:
        chunks = chunks_for_owner(db, user.id if user else None)
        result = run_workflow(
            req.question,
            req.top_k,
            chunks=chunks,
            owner_id=user.id if user else None,
            min_score=req.min_score,
        )
        run.status = "COMPLETED"
        run.trace = result["trace"]
        run.result = result
        db.commit()
        return result | {"id": run.id}
    except ProviderError as exc:
        run.status = "FAILED"
        run.error = exc.code
        db.commit()
        raise HTTPException(status_code=503, detail={"code": exc.code, "message": str(exc)})


@app.get("/api/workflow/history")
def workflow_history(user: User | None = Depends(current_user), db: Session = Depends(get_db)):
    statement = select(WorkflowRun).order_by(WorkflowRun.created_at.desc()).limit(50)
    if AUTH_ENABLED:
        statement = statement.where(WorkflowRun.owner_id == (user.id if user else None))
    return [
        {"id": item.id, "question": item.question, "status": item.status, "trace": item.trace,
         "result": item.result, "error": item.error, "created_at": item.created_at}
        for item in db.scalars(statement).all()
    ]
