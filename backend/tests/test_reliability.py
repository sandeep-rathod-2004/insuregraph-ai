import asyncio
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import sessionmaker

from app.auth import hash_password, verify_password
from app.db_models import (
    Base, ChatConversation, ChatMessage, Document, DocumentChunk, DocumentDeletion,
    EvaluationRun, GoldenDataset, GoldenDatasetVersion, GraphEdge, GraphNode,
    HumanEvaluation, ProcessingJob, User, WorkflowRun, utc_now,
)
from app.evaluation import prf, run_evaluation
from app.knowledge_graph import shortest_path, traverse
from app.llm import generate_answer, is_document_specific_question
from app.providers import OpenAIProvider
from app.retrieval import Retriever


def _synthetic_genai_chunk_texts():
    rag_section = (
        "Retrieval-Augmented Generation (RAG) combines retrieval with text generation. "
        "Its key steps are to index a knowledge source, retrieve relevant passages for a "
        "question, add those passages to the prompt, and generate an answer grounded in the "
        "retrieved evidence. For example, an assistant can retrieve a policy paragraph before "
        "answering a coverage question and cite that paragraph. "
    )
    filler = (
        "These notes also cover language models, tokens, prompts, training, inference, and "
        "responsible use of generative systems. "
    )
    texts = []
    for index in range(33):
        body = (
            rag_section + filler * 8
            if index == 16
            else f"Section {index} discusses prompting, generative models, and examples. " + filler * 8
        )
        target_length = 693 if index < 11 else 692
        texts.append((body * (target_length // len(body) + 1))[:target_length])
    return texts


def _persist_synthetic_genai_document(session_factory):
    document_id = "synthetic-genai-notes-document"
    texts = _synthetic_genai_chunk_texts()
    with session_factory() as db:
        db.add(Document(
            id=document_id,
            owner_id=None,
            filename="Gen AI Notes.pdf",
            characters=22847,
            chunk_count=len(texts),
            status="COMPLETED",
        ))
        db.add_all([
            DocumentChunk(
                id=f"synthetic-genai-notes-{index:02d}",
                document_id=document_id,
                owner_id=None,
                chunk_index=index,
                text=text,
                metadata_json={"filename": "Gen AI Notes.pdf"},
            )
            for index, text in enumerate(texts)
        ])
        db.commit()
    return document_id


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    from app import auth, database, main, providers, storage
    from app.state import state

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'api.sqlite').as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 10},
    )
    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, _record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=10000")
        cursor.close()

    TestSession = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    monkeypatch.setattr(main, "initialize_database", lambda: Base.metadata.create_all(engine))
    monkeypatch.setattr(main, "SessionLocal", TestSession)
    monkeypatch.setattr(database, "SessionLocal", TestSession)
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path / "source-files")
    monkeypatch.setattr(storage, "STORAGE_BACKEND", "local")
    monkeypatch.setattr(main, "CELERY_ENABLED", False)
    monkeypatch.setattr(main, "AUTH_ENABLED", False)
    monkeypatch.setattr(auth, "AUTH_ENABLED", False)
    monkeypatch.setattr(providers, "OPENAI_API_KEY", "")
    main.app.state.rate_buckets = {}
    state.documents.clear()
    state.chunks.clear()
    state.graph = nx.MultiGraph()

    with TestClient(main.app) as client:
        yield client, TestSession, engine, main, auth, providers
    state.documents.clear()
    state.chunks.clear()
    state.graph = nx.MultiGraph()
    engine.dispose()


def _register_authenticated_user(client, monkeypatch, main, auth, email):
    monkeypatch.setattr(main, "AUTH_ENABLED", True)
    monkeypatch.setattr(auth, "AUTH_ENABLED", True)
    monkeypatch.setattr(auth, "JWT_SECRET", "test-secret-with-more-than-thirty-two-characters")
    response = client.post(
        "/api/auth/register",
        json={"email": email, "password": "a-long-test-password-123"},
    )
    assert response.status_code == 201
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_missing_openai_key_is_explicit_and_never_fabricates():
    answer, mode = generate_answer(
        "What is in this file?",
        [{"filename": "notes.txt", "chunk_index": 0, "text": "The office opens at 9."}],
    )
    assert mode == "local_extractive_provider_not_configured"
    assert "not a generated answer" in answer


def test_empty_retrieval_returns_insufficient_context():
    answer, mode = generate_answer("Where is the office?", [])
    assert mode == "insufficient_context"
    assert "could not find supporting information" in answer


def test_chat_request_limits_accept_boundaries_and_reject_oversized_inputs(api_client, monkeypatch):
    client, _session_factory, _engine, main, _auth, _providers = api_client
    monkeypatch.setattr(main, "generate_general_answer", lambda _question: ("Test answer.", "general_ai"))

    accepted = client.post(
        "/api/chat",
        json={
            "question": "q" * 4000,
            "document_ids": [f"document-{index}" for index in range(100)],
            "answer_mode": "general",
        },
    )
    assert accepted.status_code == 200

    too_long_question = client.post(
        "/api/chat",
        json={"question": "q" * 4001, "answer_mode": "general"},
    )
    assert too_long_question.status_code == 422

    too_many_documents = client.post(
        "/api/chat",
        json={
            "question": "What is in these documents?",
            "document_ids": [f"document-{index}" for index in range(101)],
            "answer_mode": "general",
        },
    )
    assert too_many_documents.status_code == 422


def test_chat_cors_patch_preflight_and_rename_api(api_client, monkeypatch):
    client, _session_factory, _engine, main, auth, _providers = api_client
    headers = _register_authenticated_user(
        client, monkeypatch, main, auth, "cors-owner@example.test"
    )
    origin = "https://frontend.example.test"
    preflight = client.options(
        "/api/chat/conversations/example-conversation",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "PATCH",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )

    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == origin
    assert preflight.headers["access-control-allow-credentials"] == "true"
    assert {
        method.strip()
        for method in preflight.headers["access-control-allow-methods"].split(",")
    } >= {"GET", "POST", "PATCH", "DELETE"}
    existing_origin_preflight = client.options(
        "/api/chat/conversations/example-conversation",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "PATCH",
        },
    )
    assert existing_origin_preflight.headers["access-control-allow-origin"] == "http://localhost:5173"

    created = client.post(
        "/api/chat/conversations",
        json={"title": "Original title"},
        headers=headers,
    )
    assert created.status_code == 201
    renamed = client.patch(
        f"/api/chat/conversations/{created.json()['id']}",
        json={"title": "Renamed conversation"},
        headers={**headers, "Origin": origin},
    )
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Renamed conversation"
    assert renamed.headers["access-control-allow-origin"] == origin


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is a deductible?", False),
        ("How does a deductible work?", False),
        ("What is my deductible?", True),
        ("What is the deductible in my policy?", True),
        ("Does this policy cover flood damage?", True),
        ("What claim is assigned?", True),
        ("Summarize the key concepts from Gen AI Notes.pdf.", True),
        ("What is the capital of France?", False),
    ],
)
def test_chat_auto_scope_classifies_document_questions(question, expected):
    assert is_document_specific_question(question) is expected


def test_tfidf_weak_policy_overlap_is_below_chat_relevance_floor():
    from app.config import CHAT_MIN_RELEVANCE_SCORE

    retriever = object.__new__(Retriever)
    retriever.model = None
    retriever.chroma = None
    results = retriever.search(
        "What is the deductible in my policy?",
        chunks=[{
            "id": "policy-chunk",
            "document_id": "policy-1",
            "filename": "policy.pdf",
            "chunk_index": 0,
            "text": "The policy covers wind damage to the insured building.",
        }],
    )

    assert len(results) == 1
    assert results[0]["score"] < CHAT_MIN_RELEVANCE_SCORE


def test_retrieval_uses_dense_embeddings_when_database_chunks_have_none():
    class FakeEmbeddingModel:
        def encode(self, texts):
            return [
                [1.0, 0.0]
                if "rag" in text.casefold()
                or {"retrieval", "augmented", "generation"}.issubset(set(text.casefold().split()))
                else [0.0, 1.0]
                for text in texts
            ]

    retriever = object.__new__(Retriever)
    retriever.model = FakeEmbeddingModel()
    retriever.chroma = None
    results = retriever.search(
        "What is RAG?",
        chunks=[
            {
                "id": "dense-rag",
                "document_id": "dense-doc",
                "filename": "Gen AI Notes.pdf",
                "chunk_index": 0,
                "text": "Retrieval augmented generation grounds answers in evidence.",
            },
            {
                "id": "dense-distractor",
                "document_id": "dense-doc",
                "filename": "Gen AI Notes.pdf",
                "chunk_index": 1,
                "text": "Prompt design and tokenization are separate concepts.",
            },
        ],
    )

    assert results[0]["id"] == "dense-rag"
    assert results[0]["score"] == 1.0


def test_empty_chroma_result_falls_back_to_durable_database_chunks():
    class EmptyChroma:
        metadata = {"hnsw:space": "cosine"}

        def query(self, query_texts, **_kwargs):
            return {"ids": [[] for _ in query_texts], "distances": [[] for _ in query_texts]}

    retriever = object.__new__(Retriever)
    retriever.model = None
    retriever.chroma = EmptyChroma()
    results = retriever.search(
        "What is RAG?",
        chunks=[{
            "id": "db-rag",
            "document_id": "durable-doc",
            "filename": "Gen AI Notes.pdf",
            "chunk_index": 0,
            "text": "RAG means Retrieval Augmented Generation.",
        }],
        owner_id="test-owner",
    )

    assert [chunk["id"] for chunk in results] == ["db-rag"]
    assert results[0]["score"] > 0


def test_legacy_l2_chroma_distance_is_normalized_before_thresholding():
    class L2Chroma:
        metadata = {"hnsw:space": "l2"}

        def query(self, query_texts, **_kwargs):
            return {
                "ids": [["legacy-vector"]],
                "distances": [[1.0]],
            }

    retriever = object.__new__(Retriever)
    retriever.model = None
    retriever.chroma = L2Chroma()
    results = retriever.search(
        "What is RAG?",
        chunks=[{
            "id": "legacy-vector",
            "document_id": "legacy-document",
            "filename": "Gen AI Notes.pdf",
            "chunk_index": 0,
            "text": "Retrieval augmented generation.",
        }],
        owner_id="test-owner",
    )

    assert results[0]["score"] == 0.5


def test_persisted_chroma_vectors_are_searchable_after_process_restart(tmp_path):
    script = r'''
import json
import re
import sys

import chromadb
from chromadb.api.types import EmbeddingFunction
from app.retrieval import Retriever


class TestEmbeddingFunction(EmbeddingFunction[list[str]]):
    def __init__(self):
        pass

    def __call__(self, input):
        vectors = []
        for value in input:
            terms = set(re.findall(r"\w+", value.casefold()))
            matches = "rag" in terms or {"retrieval", "augmented", "generation"}.issubset(terms)
            vectors.append([1.0, 0.0] if matches else [0.0, 1.0])
        return vectors

    @staticmethod
    def name():
        return "synthetic-rag-test"

    @staticmethod
    def build_from_config(_config):
        return TestEmbeddingFunction()

    def get_config(self):
        return {}


action, path = sys.argv[1:]
client = chromadb.PersistentClient(path=path)
embedding_function = TestEmbeddingFunction()
chunks = [
    {
        "id": f"persistent-rag-chunk-{index:02d}",
        "document_id": "persistent-rag-document",
        "filename": "Gen AI Notes.pdf",
        "chunk_index": index,
        "text": (
            "Retrieval augmented generation grounds answers in evidence."
            if index == 16
            else f"Prompt design and tokenization notes for section {index}."
        ),
        "owner_id": "synthetic-owner",
    }
    for index in range(33)
]
if action == "write":
    collection = client.get_or_create_collection(
        "insuregraph_chunks",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function,
    )
    retriever = object.__new__(Retriever)
    retriever.model = None
    retriever.chroma = collection
    retriever.add(chunks)
else:
    collection = client.get_collection(
        "insuregraph_chunks",
        embedding_function=embedding_function,
    )
    retriever = object.__new__(Retriever)
    retriever.model = None
    retriever.chroma = collection
    results = retriever.search(
        "What is RAG?",
        chunks=chunks,
        owner_id="synthetic-owner",
    )
    print(json.dumps([{"id": item["id"], "score": item["score"]} for item in results]))
'''
    store_path = tmp_path / "chroma-persistence"
    environment = dict(__import__("os").environ)
    environment["CHROMA_PERSIST_DIR"] = ""
    environment["USE_SENTENCE_TRANSFORMERS"] = "false"
    command = [sys.executable, "-c", script]
    subprocess.run(
        command + ["write", str(store_path)],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    result = subprocess.run(
        command + ["read", str(store_path)],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert json.loads(result.stdout) == [{"id": "persistent-rag-chunk-16", "score": 1.0}]


def test_auth_enabled_requires_strong_jwt_secret(monkeypatch):
    from app import auth

    monkeypatch.setattr(auth, "AUTH_ENABLED", True)
    monkeypatch.setattr(auth, "JWT_SECRET", "")
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        auth.ensure_auth_configuration()


def test_openai_structured_response_is_schema_validated(monkeypatch):
    import app.providers as provider_module
    from pydantic import BaseModel

    class Example(BaseModel):
        name: str

    class FakeClient:
        class chat:
            class completions:
                @staticmethod
                def create(**_kwargs):
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content='{"name":"verified"}'))],
                        usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=10),
                    )

    monkeypatch.setattr(provider_module, "OPENAI_API_KEY", "sk-test-only")
    test_provider = OpenAIProvider(client=FakeClient())
    result = test_provider.structured("extract", Example)
    assert result.name == "verified"
    assert test_provider.usage_totals == {
        "requests": 1,
        "prompt_tokens": 7,
        "completion_tokens": 3,
        "total_tokens": 10,
    }


def test_invalid_structured_output_gets_one_correction_attempt(monkeypatch):
    import app.providers as provider_module
    from pydantic import BaseModel
    from app.providers import StructuredOutputError

    class Example(BaseModel):
        name: str

    calls = []

    class FakeClient:
        class chat:
            class completions:
                @staticmethod
                def create(**_kwargs):
                    calls.append("request")
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content='{"missing":"name"}'))]
                    )

    monkeypatch.setattr(provider_module, "OPENAI_API_KEY", "sk-test-only")
    test_provider = OpenAIProvider(client=FakeClient())
    with pytest.raises(StructuredOutputError):
        test_provider.structured("extract", Example)
    assert len(calls) == 2
    assert test_provider.usage_totals["requests"] == 2


def test_structured_extraction_rejects_hallucinations_and_unsupported_relations(monkeypatch):
    import app.llm as llm_module
    from app.models import ExtractedEntity, ExtractedRecord, ExtractedRelationship

    source = "Claim CLM-501 is linked to Policy POL-501."
    record = ExtractedRecord(
        summary_quote="Claim CLM-501",
        entities=[
            ExtractedEntity(name="CLM-501", type="CLAIM", evidence_quote="Claim CLM-501"),
            ExtractedEntity(name="CLM-501", type="CLAIM", evidence_quote="Claim CLM-501"),
            ExtractedEntity(name="CLM-999", type="CLAIM", evidence_quote="Claim CLM-999"),
            ExtractedEntity(name="POL-501", type="POLICY", evidence_quote="Policy POL-501"),
        ],
        relationships=[
            ExtractedRelationship(
                source="CLM-501",
                relation="LINKED_TO",
                target="POL-501",
                evidence_quote=source,
            ),
            ExtractedRelationship(
                source="CLM-501",
                relation="LINKED_TO",
                target="POL-501",
                evidence_quote=source,
            ),
            ExtractedRelationship(
                source="CLM-501",
                relation="GUARANTEES",
                target="POL-501",
                evidence_quote=source,
            ),
        ],
    )
    monkeypatch.setattr(llm_module.provider, "structured", lambda *_args, **_kwargs: record)
    result = llm_module.generate_structured_extract(
        source,
        "claim.txt",
        document_id="doc-501",
        source_chunks=[{
            "id": "chunk-501",
            "document_id": "doc-501",
            "chunk_index": 0,
            "text": source,
        }],
    )

    assert [(entity["type"], entity["name"]) for entity in result["entities"]] == [
        ("CLAIM", "CLM-501"),
        ("POLICY", "POL-501"),
    ]
    assert result["metadata"]["rejected_entities"] == 1
    assert result["metadata"]["duplicate_entities"] == 1
    assert len(result["relationships"]) == 1
    assert result["relationships"][0]["relation"] == "LINKED_TO"
    assert result["metadata"]["rejected_relationships"] == 1
    assert result["metadata"]["duplicate_relationships"] == 1
    assert result["relationships"][0]["evidence"]["source_document_id"] == "doc-501"
    assert result["relationships"][0]["evidence"]["source_chunk_id"] == "chunk-501"


def test_rag_answer_requires_known_source_citation(monkeypatch):
    import app.llm as llm_module
    import app.providers as provider_module

    class FakeClient:
        class chat:
            class completions:
                @staticmethod
                def create(**_kwargs):
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="[S1] Claim CLM-501 is active."))])

    monkeypatch.setattr(provider_module, "OPENAI_API_KEY", "sk-test-only")
    monkeypatch.setattr(llm_module.provider, "_client", FakeClient())
    answer, mode = generate_answer(
        "Is the claim active?",
        [{"filename": "claims.txt", "chunk_index": 0, "text": "Claim CLM-501 is active.", "score": 0.9}],
    )
    assert mode == "openai_cited_answer"
    assert answer.startswith("[S1] Claim CLM-501 is active.")

    class UnsupportedCitationClient:
        class chat:
            class completions:
                @staticmethod
                def create(**_kwargs):
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Claim is approved [S99]"))])

    monkeypatch.setattr(llm_module.provider, "_client", UnsupportedCitationClient())
    answer, mode = generate_answer(
        "Is the claim approved?",
        [{"filename": "claims.txt", "chunk_index": 0, "text": "Claim CLM-501 is active.", "score": 0.9}],
    )
    assert mode == "local_extractive_grounding_fallback"
    assert "retrieved evidence excerpts" in answer

def test_chat_strict_generation_rejects_ungrounded_provider_output(monkeypatch):
    import app.llm as llm_module
    import app.providers as provider_module

    class UnsupportedCitationClient:
        class chat:
            class completions:
                @staticmethod
                def create(**_kwargs):
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="The claim is approved. [S99]"))]
                    )

    monkeypatch.setattr(provider_module, "OPENAI_API_KEY", "sk-test-only")
    monkeypatch.setattr(llm_module.provider, "_client", UnsupportedCitationClient())
    with pytest.raises(provider_module.ProviderError) as error:
        generate_answer(
            "Is the claim approved?",
            [{"filename": "claims.txt", "chunk_index": 0, "text": "Claim CLM-501 is active.", "score": 0.9}],
            require_provider=True,
        )
    assert error.value.code == "ungrounded_provider_response"


def test_invalid_openai_credentials_are_classified_without_key_leak(monkeypatch):
    import app.providers as provider_module

    class Rejected(Exception):
        pass

    class FakeClient:
        class models:
            @staticmethod
            def retrieve(_model):
                raise Rejected()

    monkeypatch.setattr(provider_module, "OPENAI_API_KEY", "sk-test-only")
    monkeypatch.setattr(provider_module, "AuthenticationError", Rejected)
    result = OpenAIProvider(client=FakeClient()).validate_credentials()
    assert result["status"] == "invalid_credentials"
    assert "sk-test-only" not in json.dumps(result)


def test_openai_rate_limit_retries_using_retry_after(monkeypatch):
    import app.providers as provider_module

    calls = []

    class RateLimited(Exception):
        response = SimpleNamespace(headers={"retry-after": "0"})

    class FakeClient:
        class models:
            @staticmethod
            def retrieve(_model):
                calls.append("call")
                if len(calls) == 1:
                    raise RateLimited()
                return {"id": "test-model"}

    delays = []
    monkeypatch.setattr(provider_module, "OPENAI_API_KEY", "sk-test-only")
    monkeypatch.setattr(provider_module, "OPENAI_MAX_RETRIES", 1)
    monkeypatch.setattr(provider_module, "RateLimitError", RateLimited)
    monkeypatch.setattr(provider_module.time, "sleep", delays.append)
    result = OpenAIProvider(client=FakeClient()).validate_credentials()
    assert result["valid"] is True
    assert len(calls) == 2
    assert delays == [0]


def test_openai_timeout_is_retried_and_reported_without_secret(monkeypatch):
    import app.providers as provider_module

    calls = []

    class TimedOut(Exception):
        pass

    class FakeClient:
        class models:
            @staticmethod
            def retrieve(_model):
                calls.append("call")
                raise TimedOut()

    delays = []
    monkeypatch.setattr(provider_module, "OPENAI_API_KEY", "sk-test-only")
    monkeypatch.setattr(provider_module, "OPENAI_MAX_RETRIES", 1)
    monkeypatch.setattr(provider_module, "APITimeoutError", TimedOut)
    monkeypatch.setattr(provider_module.time, "sleep", delays.append)
    result = OpenAIProvider(client=FakeClient()).validate_credentials()
    assert result["status"] == "provider_unavailable"
    assert len(calls) == 2
    assert delays == [1]
    assert "sk-test-only" not in json.dumps(result)


def test_retriever_filters_document_ids_and_empty_vocabulary():
    retriever = Retriever()
    retriever.chroma = None
    retriever.model = None
    chunks = [
        {"id": "a", "document_id": "doc-a", "filename": "a.txt", "chunk_index": 0, "text": "claim alpha value"},
        {"id": "b", "document_id": "doc-b", "filename": "b.txt", "chunk_index": 0, "text": "policy beta value"},
    ]
    result = retriever.search("claim alpha", chunks=chunks, document_ids=["doc-a"])
    assert [item["document_id"] for item in result] == ["doc-a"]
    assert result[0]["score"] > 0
    assert retriever.search("the and or", chunks=chunks) == []


def test_graph_bfs_dfs_and_shortest_path():
    graph = nx.MultiGraph()
    graph.add_edge("a", "b", relation="MENTIONS")
    graph.add_edge("b", "c", relation="CO_OCCURS", inferred=True)
    graph.add_edge("a", "d", relation="MENTIONS")
    graph.add_node("a", label="Alpha")
    graph.add_node("b", label="Beta")
    graph.add_node("c", label="Gamma")
    graph.add_node("d", label="Delta")
    assert len(traverse("Alpha", depth=1, algorithm="bfs", graph=graph)["nodes"]) == 3
    assert len(traverse("Alpha", depth=1, algorithm="dfs", graph=graph)["nodes"]) == 3
    path = shortest_path("Alpha", "Gamma", graph=graph)
    assert [node["label"] for node in path["path"]] == ["Alpha", "Beta", "Gamma"]


def test_password_hash_and_verification():
    stored = hash_password("a-long-password-for-tests")
    assert stored != "a-long-password-for-tests"
    assert verify_password("a-long-password-for-tests", stored)
    assert not verify_password("wrong-password", stored)


def test_upload_persists_document_chunks_and_chat(api_client):
    client, session_factory, _engine, _main, _auth, _providers = api_client
    result = client.post(
        "/api/documents/upload",
        files=[("files", ("facts.txt", b"Claim CLM-501 is assigned to Northwind Ltd.", "text/plain"))],
    )
    assert result.status_code == 200
    document = result.json()["results"][0]
    assert document["status"] == "COMPLETED", document.get("error")
    with session_factory() as db:
        stored = db.get(Document, document["id"])
        assert stored is not None
        assert stored.status == "COMPLETED"
        job = db.get(ProcessingJob, stored.task_id)
        assert job is not None
        assert job.status == "COMPLETED"
        assert db.scalar(select(func.count()).select_from(DocumentChunk).where(DocumentChunk.document_id == stored.id)) > 0
    chat = client.post("/api/chat", json={"question": "What claim is assigned?", "top_k": 5})
    assert chat.status_code == 503
    assert chat.json()["detail"]["code"] == "provider_not_configured"
    workflow = client.post("/api/workflow/run", json={"question": "What claim is assigned?", "top_k": 5})
    assert workflow.status_code == 200
    assert [step["status"] for step in workflow.json()["trace"]] == ["completed", "completed", "completed"]


def test_chat_uses_provider_without_credential_validation_and_persists_owned_conversations(
    api_client,
    monkeypatch,
):
    client, session_factory, _engine, main, auth, _providers = api_client
    monkeypatch.setattr(main, "AUTH_ENABLED", True)
    monkeypatch.setattr(auth, "AUTH_ENABLED", True)
    monkeypatch.setattr(auth, "JWT_SECRET", "test-secret-with-more-than-thirty-two-characters")
    owner = client.post(
        "/api/auth/register",
        json={"email": "chat-owner@example.test", "password": "a-long-test-password-123"},
    ).json()
    other = client.post(
        "/api/auth/register",
        json={"email": "chat-other@example.test", "password": "another-long-password-123"},
    ).json()
    owner_headers = {"Authorization": f"Bearer {owner['access_token']}"}
    other_headers = {"Authorization": f"Bearer {other['access_token']}"}

    class FakeGemini:
        name = "gemini"
        configured = True

        def __init__(self):
            self.answer_calls = 0
            self.validation_calls = 0

        def answer(self, _question, _context):
            self.answer_calls += 1
            return "The record shows that claim CLM-501 is currently active. [S1]"

        def validate_credentials(self):
            self.validation_calls += 1
            raise AssertionError("Chat must not require credential validation.")

    from app import llm

    fake_provider = FakeGemini()
    monkeypatch.setattr(llm, "provider", fake_provider)
    monkeypatch.setattr(
        main.retriever,
        "search",
        lambda *_args, **_kwargs: [{
            "id": "chat-source-1",
            "document_id": "chat-document-1",
            "filename": "claims.pdf",
            "chunk_index": 0,
            "text": "Claim CLM-501 is active.",
            "score": 0.9,
        }],
    )

    unauthenticated_create = client.post("/api/chat/conversations", json={})
    assert unauthenticated_create.status_code == 401
    conversation_response = client.post(
        "/api/chat/conversations",
        json={},
        headers=owner_headers,
    )
    assert conversation_response.status_code == 201
    conversation_id = conversation_response.json()["id"]
    generated = client.post(
        "/api/chat",
        json={"question": "What is the current state of claim CLM-501?", "conversation_id": conversation_id},
        headers=owner_headers,
    )
    assert generated.status_code == 200
    assert generated.json()["generation_mode"] == "gemini_cited_answer"
    assert generated.json()["answer_type"] == "document_grounded"
    assert generated.json()["answer_label"] == "Grounded in uploaded documents"
    assert generated.json()["answer"].startswith("The record shows")
    assert fake_provider.answer_calls == 1
    assert fake_provider.validation_calls == 0
    with session_factory() as db:
        stored_conversation = db.get(ChatConversation, conversation_id)
        stored_message = db.scalar(
            select(ChatMessage).where(ChatMessage.conversation_id == conversation_id)
        )
        assert stored_conversation is not None
        assert stored_message is not None
        assert stored_message.owner_id == stored_conversation.owner_id
        db.add(ChatMessage(
            id="legacy-ownerless-message",
            owner_id=None,
            conversation_id=conversation_id,
            question="Legacy ownerless question",
            answer="Legacy ownerless answer",
            generation_mode="legacy",
            sources=[],
        ))
        db.commit()

    messages = client.get(
        f"/api/chat/conversations/{conversation_id}/messages",
        headers=owner_headers,
    )
    assert messages.status_code == 200
    assert [message["role"] for message in messages.json()] == ["user", "assistant"]
    assert messages.json()[1]["content"] == generated.json()["answer"]
    assert messages.json()[1]["answer_type"] == "document_grounded"
    with session_factory() as db:
        stored_conversation = db.get(ChatConversation, conversation_id)
        stored_message = db.scalar(
            select(ChatMessage).where(ChatMessage.conversation_id == conversation_id)
        )
        assert stored_conversation is not None
        assert stored_message is not None
        db.add(ChatMessage(
            id="newer-owned-message",
            owner_id=stored_conversation.owner_id,
            conversation_id=conversation_id,
            question="Latest owned conversation question",
            answer="Latest owned conversation answer",
            generation_mode="legacy",
            sources=[],
            created_at=stored_message.created_at + timedelta(seconds=1),
        ))
        db.commit()
    conversation = client.get("/api/chat/conversations", headers=owner_headers).json()[0]
    assert conversation["title"] == "What is the current state of claim CLM-501?"
    assert conversation["message_count"] == 2
    assert conversation["preview"] == "Latest owned conversation question"
    assert client.get("/api/chat/conversations", headers=other_headers).json() == []
    assert client.get(
        f"/api/chat/conversations/{conversation_id}/messages",
        headers=other_headers,
    ).status_code == 404
    assert client.patch(
        f"/api/chat/conversations/{conversation_id}",
        json={"title": "Private claim chat"},
        headers=other_headers,
    ).status_code == 404
    assert client.delete(
        f"/api/chat/conversations/{conversation_id}",
        headers=other_headers,
    ).status_code == 404
    assert client.post(
        "/api/chat",
        json={"question": "Read someone else's chat", "conversation_id": conversation_id},
        headers=other_headers,
    ).status_code == 404

    renamed = client.patch(
        f"/api/chat/conversations/{conversation_id}",
        json={"title": "Private claim chat"},
        headers=owner_headers,
    )
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Private claim chat"
    assert client.delete(
        f"/api/chat/conversations/{conversation_id}",
        headers=owner_headers,
    ).status_code == 200
    assert client.get(
        f"/api/chat/conversations/{conversation_id}/messages",
        headers=owner_headers,
    ).status_code == 404
    with session_factory() as db:
        assert db.get(ChatConversation, conversation_id) is None
        assert db.scalar(select(func.count()).select_from(ChatMessage).where(
            ChatMessage.conversation_id == conversation_id
        )) == 0


def test_auto_chat_uses_general_gemini_without_retrieving_document_chunks(api_client, monkeypatch):
    client, _session_factory, _engine, main, _auth, _providers = api_client
    from app import llm

    class FakeGemini:
        name = "gemini"
        configured = True

        def general_answer(self, question):
            assert question == "What is the capital of France?"
            return "Paris is the capital of France."

        def answer(self, *_args):
            pytest.fail("A general question must not be sent with document evidence.")

    monkeypatch.setattr(llm, "provider", FakeGemini())
    monkeypatch.setattr(main.retriever, "search", lambda *_args, **_kwargs: pytest.fail(
        "Auto general-answer routing must not retrieve document chunks."
    ))

    response = client.post(
        "/api/chat",
        json={"question": "What is the capital of France?"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Paris is the capital of France."
    assert response.json()["answer_type"] == "general_ai"
    assert response.json()["answer_label"] == "General AI — not verified against uploaded documents."
    assert response.json()["sources"] == []


def test_document_question_with_weak_irrelevant_hit_returns_insufficient_context(api_client, monkeypatch):
    client, _session_factory, _engine, main, _auth, _providers = api_client
    from app import llm

    class FakeGemini:
        name = "gemini"
        configured = True

        def answer(self, *_args):
            pytest.fail("A weakly related chunk must not be sent to Gemini.")

        def general_answer(self, *_args):
            pytest.fail("A policy-specific question must not switch to general knowledge.")

    monkeypatch.setattr(llm, "provider", FakeGemini())
    monkeypatch.setattr(main.retriever, "search", lambda *_args, **_kwargs: [{
        "id": "weak-policy-chunk",
        "document_id": "policy-1",
        "filename": "policy.pdf",
        "chunk_index": 0,
        "text": "The policy covers wind damage to the insured building.",
        "score": 0.1353,
    }])

    response = client.post(
        "/api/chat",
        json={"question": "What is the deductible in my policy?"},
    )

    assert response.status_code == 200
    assert response.json()["answer_type"] == "insufficient_context"
    assert "do not contain sufficient relevant information" in response.json()["answer"]
    assert response.json()["sources"] == []


def test_named_genai_document_query_retrieves_a_cited_rag_chunk(api_client, monkeypatch):
    client, session_factory, _engine, main, _auth, _providers = api_client
    document_id = _persist_synthetic_genai_document(session_factory)
    main.retriever.model = None
    main.retriever.chroma = None
    question = (
        "According to Gen AI Notes.pdf, explain Retrieval-Augmented Generation (RAG). "
        "Include the key steps and an example mentioned in the document."
    )
    with session_factory() as db:
        chunks = main.chunks_for_owner(db, None)
    results = main.retriever.search(question, top_k=5, chunks=chunks, owner_id="public")
    direct_results = main.retriever.search(
        "What is Retrieval-Augmented Generation?",
        top_k=5,
        chunks=chunks,
        owner_id="public",
    )

    assert len(chunks) == 33
    assert len(results) == 5
    assert [chunk["id"] for chunk in results] == [
        "synthetic-genai-notes-16",
        "synthetic-genai-notes-00",
        "synthetic-genai-notes-01",
        "synthetic-genai-notes-02",
        "synthetic-genai-notes-03",
    ]
    assert {chunk["document_id"] for chunk in results} == {document_id}
    assert results[0]["id"] == "synthetic-genai-notes-16"
    assert results[0]["document_id"] == document_id
    assert results[0]["score"] >= main.CHAT_MIN_RELEVANCE_SCORE
    assert direct_results[0]["id"] == "synthetic-genai-notes-16"
    assert direct_results[0]["score"] >= main.CHAT_MIN_RELEVANCE_SCORE

    from app import llm

    class FakeGemini:
        name = "gemini"
        configured = True

        def answer(self, _question, context):
            assert "chunk_id=synthetic-genai-notes-16" in context
            return "RAG retrieves passages and grounds generated answers. [S1]"

        def general_answer(self, *_args):
            pytest.fail("A document-scoped query must not use general knowledge.")

    monkeypatch.setattr(llm, "provider", FakeGemini())
    response = client.post(
        "/api/chat",
        json={"question": question, "answer_mode": "auto"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer_type"] == "document_grounded"
    assert payload["sources"][0]["document_id"] == document_id
    assert payload["sources"][0]["chunk_id"] == "synthetic-genai-notes-16"
    assert "[S1]" in payload["answer"]


def test_named_document_summary_uses_all_chunks_with_valid_citations(api_client, monkeypatch):
    client, session_factory, _engine, main, _auth, _providers = api_client
    document_id = _persist_synthetic_genai_document(session_factory)
    question = "Summarize the key concepts from Gen AI Notes.pdf and explain them with examples."

    from app import llm

    class FakeGemini:
        name = "gemini"
        configured = True

        def answer(self, _question, context):
            assert context.count("<evidence>") == 33
            assert "chunk_id=synthetic-genai-notes-00" in context
            assert "chunk_id=synthetic-genai-notes-32" in context
            return "The notes explain RAG and related generative AI concepts. [S1] [S33]"

        def general_answer(self, *_args):
            pytest.fail("A named document summary must use uploaded document evidence.")

    monkeypatch.setattr(llm, "provider", FakeGemini())
    response = client.post(
        "/api/chat",
        json={"question": question, "answer_mode": "documents"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer_type"] == "document_grounded"
    assert len(payload["sources"]) == 33
    assert {source["document_id"] for source in payload["sources"]} == {document_id}
    assert payload["sources"][0]["source_id"] == "S1"
    assert payload["sources"][-1]["source_id"] == "S33"


def test_chat_exposes_safe_citation_diagnostics_without_answer_text(api_client, monkeypatch, caplog):
    client, _session_factory, _engine, main, _auth, _providers = api_client
    from app import llm

    class FakeGemini:
        name = "gemini"
        configured = True

        def answer(self, _question, _context):
            return "Synthetic private answer text without a citation."

        def repair_answer(self, _question, _context, _previous_answer):
            return '{"blocks":[{"block_id":"B1","text":"Synthetic private repaired text without a citation."}]}'

        def general_answer(self, *_args):
            pytest.fail("A document question must not use general knowledge.")

    monkeypatch.setattr(llm, "provider", FakeGemini())
    monkeypatch.setattr(main.retriever, "search", lambda *_args, **_kwargs: [{
        "id": "diagnostic-chunk",
        "document_id": "diagnostic-document",
        "filename": "test-notes.pdf",
        "chunk_index": 0,
        "text": "Synthetic private evidence.",
        "score": 0.9,
    }])

    response = client.post(
        "/api/chat",
        json={"question": "According to test-notes.pdf, what does the file say?", "answer_mode": "documents"},
    )

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["code"] == "ungrounded_provider_response"
    assert detail["diagnostics"]["source_count"] == 1
    assert detail["diagnostics"]["citation_ids_found"] == []
    assert detail["diagnostics"]["unknown_citation_ids"] == []
    assert detail["diagnostics"]["has_uncited_content_lines"] is True
    assert detail["diagnostics"]["uncited_content_line_numbers"] == [1]
    assert detail["diagnostics"]["uncited_content_blocks"] == [{
        "block_index": 1,
        "kind": "paragraph",
        "line_numbers": [1],
        "block_line_numbers": [1],
    }]
    assert detail["diagnostics"]["response_empty"] is False
    assert "Synthetic private answer text" not in response.text
    assert "Synthetic private repaired text" not in response.text
    assert "Synthetic private answer text" not in caplog.text
    assert "Synthetic private repaired text" not in caplog.text


def test_chat_retrieval_never_uses_another_users_document_chunks(api_client, monkeypatch):
    client, session_factory, _engine, main, auth, _providers = api_client
    monkeypatch.setattr(main, "AUTH_ENABLED", True)
    monkeypatch.setattr(auth, "AUTH_ENABLED", True)
    monkeypatch.setattr(auth, "JWT_SECRET", "test-secret-with-more-than-thirty-two-characters")
    owner_a = client.post(
        "/api/auth/register",
        json={"email": "retrieval-owner-a@example.test", "password": "a-long-test-password-123"},
    ).json()
    owner_b = client.post(
        "/api/auth/register",
        json={"email": "retrieval-owner-b@example.test", "password": "another-long-password-123"},
    ).json()
    with session_factory() as db:
        user_a = db.scalar(select(User).where(User.email == "retrieval-owner-a@example.test"))
        user_b = db.scalar(select(User).where(User.email == "retrieval-owner-b@example.test"))
        db.add(Document(
            id="retrieval-private-document",
            owner_id=user_a.id,
            filename="private-policy.txt",
            status="COMPLETED",
        ))
        db.add(DocumentChunk(
            id="retrieval-private-chunk",
            document_id="retrieval-private-document",
            owner_id=user_a.id,
            chunk_index=0,
            text="Policy PL-987 covers wind damage.",
        ))
        db.commit()
        owner_a_id = user_a.id
        owner_b_id = user_b.id

    from app import llm

    class FakeGemini:
        name = "gemini"
        configured = True

        def answer(self, _question, _context):
            return "Policy PL-987 covers wind damage. [S1]"

        def general_answer(self, *_args):
            pytest.fail("This test explicitly requests document answers.")

    monkeypatch.setattr(llm, "provider", FakeGemini())
    searched_document_ids = []

    def search(_question, _top_k, chunks=None, **_kwargs):
        searched_document_ids.extend(chunk["document_id"] for chunk in chunks or [])
        return [dict(chunk, score=0.9) for chunk in chunks or []]

    monkeypatch.setattr(main.retriever, "search", search)
    response_b = client.post(
        "/api/chat",
        json={
            "question": "What does this policy cover?",
            "answer_mode": "documents",
            "document_ids": ["retrieval-private-document"],
        },
        headers={"Authorization": f"Bearer {owner_b['access_token']}"},
    )
    response_a = client.post(
        "/api/chat",
        json={
            "question": "What does this policy cover?",
            "answer_mode": "documents",
            "document_ids": ["retrieval-private-document"],
        },
        headers={"Authorization": f"Bearer {owner_a['access_token']}"},
    )

    assert owner_a_id != owner_b_id
    assert response_b.status_code == 200
    assert response_b.json()["answer_type"] == "insufficient_context"
    assert response_b.json()["sources"] == []
    assert response_a.status_code == 200
    assert response_a.json()["answer_type"] == "document_grounded"
    assert response_a.json()["sources"][0]["document_id"] == "retrieval-private-document"
    assert searched_document_ids == ["retrieval-private-document"]


def test_provider_failure_rolls_back_new_chat_conversation(api_client, monkeypatch):
    client, session_factory, _engine, main, auth, providers = api_client
    monkeypatch.setattr(main, "AUTH_ENABLED", True)
    monkeypatch.setattr(auth, "AUTH_ENABLED", True)
    monkeypatch.setattr(auth, "JWT_SECRET", "test-secret-with-more-than-thirty-two-characters")
    registered = client.post(
        "/api/auth/register",
        json={"email": "failed-chat@example.test", "password": "a-long-test-password-123"},
    ).json()
    headers = {"Authorization": f"Bearer {registered['access_token']}"}
    monkeypatch.setattr(
        main.retriever,
        "search",
        lambda *_args, **_kwargs: [{
            "id": "chat-source-failure",
            "document_id": "chat-document-failure",
            "filename": "claims.pdf",
            "chunk_index": 0,
            "text": "Claim CLM-501 is active.",
            "score": 0.9,
        }],
    )

    def fail_generation(*_args, **_kwargs):
        raise providers.ProviderError("provider_unavailable", "Provider is temporarily unavailable.")

    monkeypatch.setattr(main, "generate_answer", fail_generation)
    failed = client.post(
        "/api/chat",
        json={"question": "What is the current state of claim CLM-501?"},
        headers=headers,
    )
    assert failed.status_code == 503
    assert failed.json()["detail"]["code"] == "provider_unavailable"
    with session_factory() as db:
        assert db.scalar(select(func.count()).select_from(ChatConversation)) == 0
        assert db.scalar(select(func.count()).select_from(ChatMessage)) == 0


def test_chat_conversation_filter_is_unrestricted_when_authentication_is_disabled(api_client):
    client, session_factory, _engine, _main, _auth, _providers = api_client
    with session_factory() as db:
        db.add_all([
            User(
                id="disabled-auth-owner-a",
                email="disabled-owner-a@example.test",
                password_hash="unused",
            ),
            User(
                id="disabled-auth-owner-b",
                email="disabled-owner-b@example.test",
                password_hash="unused",
            ),
        ])
        db.commit()
        db.add_all([
            ChatConversation(id="disabled-auth-conversation-a", owner_id="disabled-auth-owner-a", title="A"),
            ChatConversation(id="disabled-auth-conversation-b", owner_id="disabled-auth-owner-b", title="B"),
            ChatConversation(id="disabled-auth-conversation-public", owner_id=None, title="Public"),
        ])
        db.commit()

    response = client.get("/api/chat/conversations")
    assert response.status_code == 200
    assert {conversation["id"] for conversation in response.json()} == {
        "disabled-auth-conversation-a",
        "disabled-auth-conversation-b",
        "disabled-auth-conversation-public",
    }


def test_multiple_uploads_are_isolated_and_delete_cascades(api_client):
    client, session_factory, _engine, _main, _auth, _providers = api_client
    response = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("good.txt", b"Invoice INV-912 is due Monday.", "text/plain")),
            ("files", ("bad.zip", b"invalid archive", "application/zip")),
        ],
    )
    results = response.json()["results"]
    assert results[0]["status"] == "COMPLETED", results
    assert results[1]["status"] == "FAILED"
    assert results[1]["error"]["error_code"] == "UNSUPPORTED_FORMAT"
    doc_id = results[0]["id"]
    assert client.get("/api/graph").json()["nodes"]
    with session_factory() as db:
        source_path = db.get(Document, doc_id).source_path
    assert source_path and Path(source_path).is_file()
    assert client.delete(f"/api/documents/{doc_id}").status_code == 200
    assert not Path(source_path).exists()
    assert client.get("/api/graph").json()["nodes"] == []
    with session_factory() as db:
        assert db.get(Document, doc_id) is None
        assert db.scalar(select(func.count()).select_from(DocumentChunk).where(DocumentChunk.document_id == doc_id)) == 0
        assert db.get(GraphNode, f"document:{doc_id}") is None
        assert db.scalar(select(func.count()).select_from(GraphEdge).where(GraphEdge.document_id == doc_id)) == 0


def test_pdf_upload_response_reports_completed_queued_processing_and_failed_states(
    api_client,
    monkeypatch,
):
    client, session_factory, _engine, main, _auth, _providers = api_client
    from app import document_service, tasks
    from app.celery_app import celery_app

    original_extract_text = document_service.extract_text
    monkeypatch.setattr(document_service, "extract_text", lambda *_args: "Policy PL-501 covers fire damage.")
    completed_response = client.post(
        "/api/documents/upload",
        files=[("files", ("policy.pdf", b"pdf test payload", "application/pdf"))],
    )
    assert completed_response.status_code == 200
    completed = completed_response.json()["results"][0]
    assert completed["status"] == "COMPLETED"
    assert next(item for item in client.get("/api/documents").json() if item["id"] == completed["id"])["status"] == "COMPLETED"

    class BrokerConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def ensure_connection(self, max_retries):
            assert max_retries == 0

        def Producer(self):
            return self

    monkeypatch.setattr(main, "CELERY_ENABLED", True)
    monkeypatch.setattr(main, "ASYNC_PROCESSING_THRESHOLD_MB", 0)
    monkeypatch.setattr(celery_app, "connection_for_write", BrokerConnection)
    published = []
    monkeypatch.setattr(tasks.process_document_task, "apply_async", lambda **kwargs: published.append(kwargs))
    queued_response = client.post(
        "/api/documents/upload",
        files=[("files", ("queued.pdf", b"pdf queued payload", "application/pdf"))],
    )
    assert queued_response.status_code == 200
    queued = queued_response.json()["results"][0]
    assert queued["status"] == "QUEUED"
    assert len(published) == 1
    assert next(item for item in client.get("/api/documents").json() if item["id"] == queued["id"])["status"] == "QUEUED"
    with session_factory() as db:
        queued_document = db.get(Document, queued["id"])
        queued_job = db.get(ProcessingJob, queued_document.task_id)
        assert queued_job.status == "QUEUED"
        queued_document.status = "PROCESSING"
        db.commit()
    processing = next(item for item in client.get("/api/documents").json() if item["id"] == queued["id"])
    assert processing["status"] == "PROCESSING"

    monkeypatch.setattr(main, "CELERY_ENABLED", False)
    monkeypatch.setattr(document_service, "extract_text", original_extract_text)
    failed_response = client.post(
        "/api/documents/upload",
        files=[("files", ("bad.zip", b"not a supported document", "application/zip"))],
    )
    assert failed_response.status_code == 200
    failed = failed_response.json()["results"][0]
    assert failed["status"] == "FAILED"
    assert failed["error"]["error_code"] == "UNSUPPORTED_FORMAT"


def test_concurrent_uploads_are_persisted(api_client):
    client, session_factory, _engine, _main, _auth, _providers = api_client

    def upload(index):
        return client.post(
            "/api/documents/upload",
            files=[("files", (f"parallel-{index}.txt", f"Claim CLM-{900 + index} is assigned to Northwind Ltd.".encode(), "text/plain"))],
        )

    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(upload, range(3)))
    assert all(result.status_code == 200 for result in results)
    assert all(result.json()["results"][0]["status"] == "COMPLETED" for result in results)
    with session_factory() as db:
        assert db.scalar(select(func.count()).select_from(Document)) == 3
        assert db.scalar(select(func.count()).select_from(GraphEdge).where(GraphEdge.relation == "CO_OCCURS")) == 3
        first_document = db.scalar(select(Document).order_by(Document.filename)).id
        from app.graph_store import restore_graph
        restore_graph(db)
    from app.document_service import process_document
    with session_factory() as db:
        process_document(db, first_document, b"Claim CLM-900 is assigned to Northwind Ltd.")
    with session_factory() as db:
        assert db.scalar(select(func.count()).select_from(GraphEdge).where(GraphEdge.relation == "CO_OCCURS")) == 3


def test_reprocessing_replaces_stale_in_memory_chunks(api_client):
    _client, session_factory, _engine, _main, _auth, _providers = api_client
    from app.document_service import process_document
    from app.state import state

    with session_factory() as db:
        db.add(Document(
            id="reprocess-document",
            owner_id=None,
            filename="reprocess.txt",
            status="FAILED",
        ))
        db.commit()

    state.chunks.append({
        "id": "reprocess-document-stale",
        "document_id": "reprocess-document",
        "filename": "reprocess.txt",
        "chunk_index": 0,
        "text": "Stale chunk text.",
        "owner_id": None,
    })
    with session_factory() as db:
        process_document(
            db,
            "reprocess-document",
            b"Claim CLM-901 is active.",
        )

    chunks = [
        chunk for chunk in state.chunks
        if chunk.get("document_id") == "reprocess-document"
    ]
    assert len(chunks) == 1
    assert chunks[0]["text"] == "Claim CLM-901 is active."


def test_authenticated_routes_enforce_tenant_ownership(api_client, monkeypatch):
    client, _session_factory, _engine, main, auth, _providers = api_client
    monkeypatch.setattr(main, "AUTH_ENABLED", True)
    monkeypatch.setattr(auth, "AUTH_ENABLED", True)
    monkeypatch.setattr(auth, "JWT_SECRET", "test-secret-with-more-than-thirty-two-characters")
    register = client.post("/api/auth/register", json={"email": "owner@example.test", "password": "a-long-test-password-123"})
    assert register.status_code == 201
    token = register.json()["access_token"]
    login = client.post("/api/auth/login", json={"email": "owner@example.test", "password": "a-long-test-password-123"})
    assert login.status_code == 200
    assert login.json()["access_token"]
    invalid_login = client.post(
        "/api/auth/login",
        json={"email": "unregistered@example.test", "password": "a-long-test-password-123"},
    )
    assert invalid_login.status_code == 401
    assert client.post(
        "/api/auth/register",
        json={"email": "not-an-email", "password": "a-long-test-password-123"},
    ).status_code == 422
    assert client.post(
        "/api/auth/register",
        json={"email": "short-password@example.test", "password": "too-short"},
    ).status_code == 422
    assert client.get("/api/documents").status_code == 401
    assert client.get("/api/documents", headers={"Authorization": "Bearer invalid-token"}).status_code == 401
    uploaded = client.post(
        "/api/documents/upload",
        headers={"Authorization": f"Bearer {token}"},
        files=[("files", ("owned.txt", b"Policy PL-123 is active.", "text/plain"))],
    )
    assert uploaded.status_code == 200
    document_id = uploaded.json()["results"][0]["id"]
    assert len(client.get("/api/documents", headers={"Authorization": f"Bearer {token}"}).json()) == 1
    owned_file = client.get(
        f"/api/documents/{document_id}/file",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert owned_file.status_code == 200
    assert owned_file.content == b"Policy PL-123 is active."
    assert owned_file.headers["content-disposition"].startswith("attachment;")
    other = client.post("/api/auth/register", json={"email": "other@example.test", "password": "another-long-password-123"})
    other_token = other.json()["access_token"]
    assert client.get("/api/documents", headers={"Authorization": f"Bearer {other_token}"}).json() == []
    assert client.get(
        f"/api/documents/{document_id}/file",
        headers={"Authorization": f"Bearer {other_token}"},
    ).status_code == 404


def test_original_document_file_previews_pdf_and_downloads_other_types(api_client, monkeypatch):
    client, session_factory, _engine, main, _auth, _providers = api_client
    pdf_source = "supabase://test/pdf"
    text_source = "supabase://test/text"
    renamed_source = "supabase://test/renamed"
    missing_signature_source = "supabase://test/missing-signature"
    with session_factory() as db:
        db.add_all([
            Document(
                id="preview-pdf-document",
                owner_id=None,
                filename="3rd sem result (1).pdf",
                source_path=pdf_source,
                status="COMPLETED",
            ),
            Document(
                id="preview-text-document",
                owner_id=None,
                filename="notes.txt",
                source_path=text_source,
                status="COMPLETED",
            ),
            Document(
                id="renamed-non-pdf-document",
                owner_id=None,
                filename="renamed.html.pdf",
                source_path=renamed_source,
                status="COMPLETED",
            ),
            Document(
                id="missing-signature-document",
                owner_id=None,
                filename="missing-signature.pdf",
                source_path=missing_signature_source,
                status="COMPLETED",
            ),
            Document(
                id="missing-source-document",
                owner_id=None,
                filename="missing.pdf",
                source_path=None,
                status="COMPLETED",
            ),
        ])
        db.commit()
    monkeypatch.setattr(
        main,
        "read_source",
        lambda source: {
            pdf_source: b"%PDF-1.7 test",
            text_source: b"Original notes",
            renamed_source: b"<html>Not a PDF</html>",
            missing_signature_source: b"",
        }[source],
    )

    pdf_response = client.get("/api/documents/preview-pdf-document/file")
    assert pdf_response.status_code == 200
    assert pdf_response.content == b"%PDF-1.7 test"
    assert pdf_response.headers["content-type"] == "application/pdf"
    assert pdf_response.headers["content-disposition"].startswith("inline;")
    assert "3rd%20sem%20result%20%281%29.pdf" in pdf_response.headers["content-disposition"]
    assert pdf_response.headers["cache-control"] == "private, no-store"
    assert pdf_response.headers["x-content-type-options"] == "nosniff"

    renamed_response = client.get("/api/documents/renamed-non-pdf-document/file")
    assert renamed_response.status_code == 200
    assert renamed_response.content == b"<html>Not a PDF</html>"
    assert renamed_response.headers["content-type"] == "application/octet-stream"
    assert renamed_response.headers["content-disposition"].startswith("attachment;")

    missing_signature_response = client.get("/api/documents/missing-signature-document/file")
    assert missing_signature_response.status_code == 200
    assert missing_signature_response.content == b""
    assert missing_signature_response.headers["content-type"] == "application/octet-stream"
    assert missing_signature_response.headers["content-disposition"].startswith("attachment;")

    text_response = client.get("/api/documents/preview-text-document/file")
    assert text_response.status_code == 200
    assert text_response.content == b"Original notes"
    assert text_response.headers["content-disposition"].startswith("attachment;")

    missing_response = client.get("/api/documents/missing-source-document/file")
    assert missing_response.status_code == 410


def test_redis_outage_returns_persisted_queue_error(api_client, monkeypatch):
    client, session_factory, _engine, main, _auth, _providers = api_client
    from app import tasks
    from app.celery_app import celery_app

    monkeypatch.setattr(main, "CELERY_ENABLED", True)
    monkeypatch.setattr(main, "ASYNC_PROCESSING_THRESHOLD_MB", 0)

    class BrokerConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def ensure_connection(self, max_retries):
            assert max_retries == 0

        def Producer(self):
            return self

    monkeypatch.setattr(celery_app, "connection_for_write", BrokerConnection)

    def fail_publish(**kwargs):
        assert kwargs["retry"] is False
        assert kwargs["producer"] is not None
        raise ConnectionError("broker unavailable")

    monkeypatch.setattr(tasks.process_document_task, "apply_async", fail_publish)
    result = client.post(
        "/api/documents/upload",
        files=[("files", ("large.txt", b"X" * 2048, "text/plain"))],
    ).json()["results"][0]
    assert result["status"] == "QUEUED"
    with session_factory() as db:
        stored = db.get(Document, result["id"])
        assert stored.status == "QUEUED"
        job = db.get(ProcessingJob, stored.task_id)
        assert job.status == "QUEUED"
        assert job.last_error["error_code"] == "QUEUE_PUBLISH_FAILED"
        assert job.attempts == 0


def test_health_response_contains_no_workspace_or_provider_details(api_client):
    client, *_ = api_client

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "auth_required": False,
        "processing_ready": True,
        "dependencies": {
            "database": "available",
            "broker": "not_required",
            "worker": "not_required",
        },
    }


def test_health_is_public_and_reports_auth_and_missing_worker(api_client, monkeypatch):
    client, _session_factory, _engine, main, auth, _providers = api_client
    from app import celery_app as celery_module

    class ReadyRedis:
        @staticmethod
        def from_url(*_args, **_kwargs):
            return ReadyRedis()

        def ping(self):
            return True

        def close(self):
            pass

    monkeypatch.setattr(main, "AUTH_ENABLED", True)
    monkeypatch.setattr(auth, "AUTH_ENABLED", True)
    monkeypatch.setattr(main, "CELERY_ENABLED", True)
    monkeypatch.setattr(main, "Redis", ReadyRedis)
    monkeypatch.setattr(celery_module.celery_app.control, "ping", lambda timeout: [])

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "degraded",
        "auth_required": True,
        "processing_ready": False,
        "dependencies": {
            "database": "available",
            "broker": "available",
            "worker": "unavailable",
        },
    }
    assert client.get("/api/documents").status_code == 401


def test_health_reports_broker_failure_without_exposing_connection_details(api_client, monkeypatch):
    client, _session_factory, _engine, main, _auth, _providers = api_client

    class UnavailableRedis:
        @staticmethod
        def from_url(*_args, **_kwargs):
            return UnavailableRedis()

        def ping(self):
            raise ConnectionError("private broker connection detail")

        def close(self):
            pass

    monkeypatch.setattr(main, "AUTH_ENABLED", True)
    monkeypatch.setattr(main, "CELERY_ENABLED", True)
    monkeypatch.setattr(main, "Redis", UnavailableRedis)

    response = client.get("/api/health")

    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "auth_required": True,
        "processing_ready": False,
        "dependencies": {
            "database": "available",
            "broker": "unavailable",
            "worker": "unavailable",
        },
    }
    assert "private broker connection detail" not in response.text


def test_database_outage_is_reported_without_internal_details(api_client):
    client, _session_factory, _engine, main, _auth, _providers = api_client

    class UnavailableSession:
        def execute(self, *_args, **_kwargs):
            raise RuntimeError("database offline")

    def unavailable_db():
        yield UnavailableSession()

    main.app.dependency_overrides[main.get_db] = unavailable_db
    try:
        response = client.get("/api/health")
    finally:
        main.app.dependency_overrides.pop(main.get_db, None)
    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "auth_required": False,
        "processing_ready": False,
        "dependencies": {
            "database": "unavailable",
            "broker": "not_required",
            "worker": "not_required",
        },
    }


def test_provider_status_and_validation_require_authentication(api_client, monkeypatch):
    client, _session_factory, _engine, main, auth, _providers = api_client
    monkeypatch.setattr(main, "AUTH_ENABLED", True)
    monkeypatch.setattr(auth, "AUTH_ENABLED", True)
    monkeypatch.setattr(auth, "JWT_SECRET", "test-only-jwt-secret-with-sufficient-length")

    status = client.get("/api/llm/status")
    validation = client.post("/api/llm/validate")

    assert status.status_code == 401
    assert validation.status_code == 401

    headers = _register_authenticated_user(
        client,
        monkeypatch,
        main,
        auth,
        "llm-status@example.test",
    )
    authenticated_status = client.get("/api/llm/status", headers=headers)
    assert authenticated_status.status_code == 200
    assert authenticated_status.json()["auth_required"] is True


def test_upload_rejects_too_many_files(api_client, monkeypatch):
    client, _session_factory, _engine, main, _auth, _providers = api_client
    monkeypatch.setattr(main, "MAX_UPLOAD_FILES", 1)

    response = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("one.txt", b"one", "text/plain")),
            ("files", ("two.txt", b"two", "text/plain")),
        ],
    )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "TOO_MANY_FILES"


def test_upload_request_limit_rejects_declared_and_streamed_oversize_bodies():
    from app.main import UploadRequestSizeLimitMiddleware

    async def terminal_app(_scope, receive, _send):
        while True:
            message = await receive()
            if message["type"] != "http.request" or not message.get("more_body", False):
                break

    async def run(scope, messages, max_bytes=5):
        sent = []

        async def receive():
            return messages.pop(0)

        async def send(message):
            sent.append(message)

        middleware = UploadRequestSizeLimitMiddleware(terminal_app, max_bytes)
        await middleware(scope, receive, send)
        return sent

    declared = asyncio.run(run(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/documents/upload",
            "headers": [(b"content-length", b"6")],
        },
        [],
    ))
    assert declared[0]["status"] == 413

    streamed = asyncio.run(run(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/documents/upload",
            "headers": [],
        },
        [
            {"type": "http.request", "body": b"1234", "more_body": True},
            {"type": "http.request", "body": b"56", "more_body": False},
        ],
    ))
    assert streamed[0]["status"] == 413
    assert b"upload_request_too_large" in streamed[1]["body"]


def test_user_settings_persist_owner_preferences_and_email(api_client, monkeypatch):
    client, session_factory, _engine, main, auth, _providers = api_client
    owner_headers = _register_authenticated_user(
        client,
        monkeypatch,
        main,
        auth,
        "settings-owner@example.test",
    )
    other_headers = _register_authenticated_user(
        client,
        monkeypatch,
        main,
        auth,
        "settings-other@example.test",
    )

    initial = client.get("/api/settings", headers=owner_headers)
    assert initial.status_code == 200
    assert initial.json()["email"] == "settings-owner@example.test"
    assert initial.json()["preferences"] == {
        "default_answer_mode": "auto",
        "default_top_k": 5,
        "default_min_score": 0.0,
    }

    updated = client.patch(
        "/api/settings",
        headers=owner_headers,
        json={
            "email": "settings-owner-updated@example.test",
            "preferences": {
                "default_answer_mode": "documents",
                "default_top_k": 8,
                "default_min_score": 0.25,
            },
        },
    )
    assert updated.status_code == 200
    assert updated.json()["email"] == "settings-owner-updated@example.test"
    assert updated.json()["preferences"]["default_answer_mode"] == "documents"

    reloaded = client.get("/api/settings", headers=owner_headers)
    assert reloaded.status_code == 200
    assert reloaded.json()["preferences"]["default_top_k"] == 8

    conflict = client.patch(
        "/api/settings",
        headers=other_headers,
        json={"email": "settings-owner-updated@example.test"},
    )
    assert conflict.status_code == 409

    with session_factory() as db:
        owner = db.scalar(
            select(User).where(User.email == "settings-owner-updated@example.test")
        )
        assert owner is not None
        assert owner.preferences["default_min_score"] == 0.25


def test_dashboard_activity_is_owner_scoped_and_real(api_client, monkeypatch):
    client, session_factory, _engine, main, auth, _providers = api_client
    owner_headers = _register_authenticated_user(
        client,
        monkeypatch,
        main,
        auth,
        "dashboard-owner@example.test",
    )
    other_headers = _register_authenticated_user(
        client,
        monkeypatch,
        main,
        auth,
        "dashboard-other@example.test",
    )
    with session_factory() as db:
        owner = db.scalar(
            select(User).where(User.email == "dashboard-owner@example.test")
        )
        other = db.scalar(
            select(User).where(User.email == "dashboard-other@example.test")
        )
        db.add_all([
            Document(
                id="dashboard-owner-document",
                owner_id=owner.id,
                filename="owner-document.txt",
                status="COMPLETED",
            ),
            Document(
                id="dashboard-other-document",
                owner_id=other.id,
                filename="other-document.txt",
                status="COMPLETED",
            ),
            ChatMessage(
                id="dashboard-owner-chat",
                owner_id=owner.id,
                question="Owner question?",
                answer="Owner answer.",
                generation_mode="document_grounded",
                sources=[],
            ),
            EvaluationRun(
                id="dashboard-owner-evaluation",
                owner_id=owner.id,
                metrics={"examples": 1},
                results=[],
                methodology="test",
                dataset_name="Owner dataset",
                dataset_version="owner-v1",
            ),
            WorkflowRun(
                id="dashboard-owner-workflow",
                owner_id=owner.id,
                question="Owner workflow?",
                status="COMPLETED",
                trace=[],
                result={},
            ),
        ])
        db.commit()

    owner_activity = client.get(
        "/api/dashboard/activity",
        headers=owner_headers,
    )
    assert owner_activity.status_code == 200
    assert {item["type"] for item in owner_activity.json()} == {
        "document",
        "chat",
        "evaluation",
        "workflow",
    }
    assert all(
        "other" not in item["title"].casefold()
        for item in owner_activity.json()
    )

    other_activity = client.get(
        "/api/dashboard/activity",
        headers=other_headers,
    )
    assert other_activity.status_code == 200
    assert [item["title"] for item in other_activity.json()] == ["other-document.txt"]


def test_evaluation_request_limit_enforces_streamed_body_boundaries():
    from app.main import EvaluationRequestSizeLimitMiddleware

    async def terminal_app(_scope, receive, send):
        while True:
            message = await receive()
            if message["type"] != "http.request" or not message.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def run(chunks, max_bytes=8, path="/api/evaluation/run", headers=None):
        sent = []
        receive_calls = 0
        messages = [
            {
                "type": "http.request",
                "body": chunk,
                "more_body": index < len(chunks) - 1,
            }
            for index, chunk in enumerate(chunks)
        ]

        async def receive():
            nonlocal receive_calls
            receive_calls += 1
            return messages.pop(0)

        async def send(message):
            sent.append(message)

        middleware = EvaluationRequestSizeLimitMiddleware(terminal_app, max_bytes)
        await middleware(
            {
                "type": "http",
                "method": "POST",
                "path": path,
                "headers": headers or [],
            },
            receive,
            send,
        )
        return sent, receive_calls

    below_limit, _ = asyncio.run(run([b'{"a":1}']))
    at_limit, _ = asyncio.run(run([b'{"a":12}']))
    above_limit, _ = asyncio.run(run([b'{"a":123}']))
    whitespace_heavy, calls = asyncio.run(run([b'{"a":1}', b"  "]))
    unrelated_endpoint, _ = asyncio.run(run(
        [b'{"a":123}'],
        path="/api/evaluation/history",
    ))
    declared_oversize, declared_calls = asyncio.run(run(
        [],
        headers=[(b"content-length", b"9")],
    ))

    assert below_limit[0]["status"] == 200
    assert at_limit[0]["status"] == 200
    assert above_limit[0]["status"] == 413
    assert b"evaluation_request_too_large" in above_limit[1]["body"]
    assert whitespace_heavy[0]["status"] == 413
    assert calls == 2
    assert unrelated_endpoint[0]["status"] == 200
    assert declared_oversize[0]["status"] == 413
    assert declared_calls == 0


def test_evaluation_request_limit_passes_disconnect_without_false_413():
    from app.main import EvaluationRequestSizeLimitMiddleware

    received = []
    sent = []

    async def terminal_app(_scope, receive, send):
        received.append(await receive())
        received.append(await receive())
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"disconnected"})

    messages = [
        {"type": "http.request", "body": b"1234", "more_body": True},
        {"type": "http.disconnect"},
    ]

    async def receive():
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    async def run():
        middleware = EvaluationRequestSizeLimitMiddleware(terminal_app, max_bytes=8)
        await asyncio.wait_for(
            middleware(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/api/evaluation/run",
                    "headers": [],
                },
                receive,
                send,
            ),
            timeout=1,
        )

    asyncio.run(run())

    assert received[0]["type"] == "http.request"
    assert received[1]["type"] == "http.disconnect"
    assert sent[0]["status"] == 200
    assert all(message.get("status") != 413 for message in sent)


def test_evaluation_request_size_limit_middleware_is_registered():
    from app.main import (
        MAX_EVALUATION_REQUEST_BYTES,
        EvaluationRequestSizeLimitMiddleware,
        app,
    )

    assert any(
        middleware.cls is EvaluationRequestSizeLimitMiddleware
        and middleware.kwargs["max_bytes"] == MAX_EVALUATION_REQUEST_BYTES
        for middleware in app.user_middleware
    )


def test_evaluation_request_limit_runs_through_full_app_middleware_stack(
    api_client, monkeypatch
):
    client, _session_factory, _engine, main, _auth, _providers = api_client
    from app import evaluation

    calls = []

    def fake_run(dataset, chunks=None, owner_id=None, dataset_version=None, use_provider=False):
        calls.append((dataset, chunks, owner_id, dataset_version))
        return {
            "metrics": {"methodology": "middleware-integration"},
            "results": [],
        }

    monkeypatch.setattr(evaluation, "run_evaluation", fake_run)
    normal = client.post("/api/evaluation/run", json={
        "dataset_id": "middleware-integration",
        "version": "1.0",
        "schema_version": 1,
        "chunks": [],
        "examples": [{"question": "Does the normal request reach the route?"}],
    })
    assert normal.status_code == 200
    assert len(calls) == 1

    oversized = client.post(
        "/api/evaluation/run",
        content=b" " * (main.MAX_EVALUATION_REQUEST_BYTES + 1),
        headers={"content-type": "application/json"},
    )
    assert oversized.status_code == 413
    assert oversized.json()["detail"]["code"] == "evaluation_request_too_large"
    assert len(calls) == 1

    def invoke_chunked(body_chunks):
        async def run_asgi_request():
            messages = [
                {
                    "type": "http.request",
                    "body": body,
                    "more_body": index < len(body_chunks) - 1,
                }
                for index, body in enumerate(body_chunks)
            ]
            sent = []

            async def receive():
                if messages:
                    return messages.pop(0)
                return {"type": "http.disconnect"}

            async def send(message):
                sent.append(message)

            scope = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/api/evaluation/run",
                "raw_path": b"/api/evaluation/run",
                "query_string": b"",
                "root_path": "",
                "headers": [
                    (b"host", b"testserver"),
                    (b"content-type", b"application/json"),
                    (b"transfer-encoding", b"chunked"),
                ],
                "client": ("testclient", 50000),
                "server": ("testserver", 80),
                "state": {},
            }
            assert all(name != b"content-length" for name, _ in scope["headers"])
            await asyncio.wait_for(main.app(scope, receive, send), timeout=15)
            status = next(
                message["status"]
                for message in sent
                if message["type"] == "http.response.start"
            )
            response_body = b"".join(
                message.get("body", b"")
                for message in sent
                if message["type"] == "http.response.body"
            )
            return status, response_body

        return asyncio.run(run_asgi_request())

    chunked_payload = json.dumps({
        "dataset_id": "chunked-middleware-integration",
        "version": "1.0",
        "schema_version": 1,
        "chunks": [],
        "examples": [{"question": "Does a chunked request reach the route?"}],
    }).encode("utf-8")
    chunked_below_limit = invoke_chunked([
        chunked_payload[: len(chunked_payload) // 2],
        chunked_payload[len(chunked_payload) // 2 :],
    ])
    assert chunked_below_limit[0] == 200
    assert len(calls) == 2

    max_bytes = main.MAX_EVALUATION_REQUEST_BYTES
    chunked_oversized = invoke_chunked([
        b" " * (max_bytes // 2),
        b" " * (max_bytes - max_bytes // 2 + 1),
    ])
    assert chunked_oversized[0] == 413, chunked_oversized[1]
    assert json.loads(chunked_oversized[1])["detail"]["code"] == "evaluation_request_too_large"
    assert len(calls) == 2


def test_storage_outage_does_not_report_retry_source_as_missing_or_delete_record(
    api_client, monkeypatch
):
    client, session_factory, _engine, main, _auth, _providers = api_client
    from app import deletion_jobs

    upload = client.post(
        "/api/documents/upload",
        files=[("files", ("retained.txt", b"Policy PL-778 is active.", "text/plain"))],
    )
    document = upload.json()["results"][0]
    with session_factory() as db:
        stored = db.get(Document, document["id"])
        stored.status = "FAILED"
        job = db.get(ProcessingJob, stored.task_id)
        job.status = "FAILED"
        db.commit()

    def storage_unavailable(_source_key):
        raise main.StorageError("not shown")

    monkeypatch.setattr(main, "source_exists", storage_unavailable)
    retry = client.post(f"/api/documents/{document['id']}/retry")

    assert retry.status_code == 503
    assert retry.json()["detail"] == "Document storage is temporarily unavailable."
    with session_factory() as db:
        assert db.get(Document, document["id"]) is not None

    with session_factory() as db:
        source_path = db.get(Document, document["id"]).source_path

    original_remove_source = deletion_jobs.remove_source
    monkeypatch.setattr(deletion_jobs, "remove_source", storage_unavailable)
    deletion = client.delete(f"/api/documents/{document['id']}")

    assert deletion.status_code == 202
    assert deletion.json()["cleanup_status"] == "PENDING"
    with session_factory() as db:
        assert db.get(Document, document["id"]) is None
        outbox = db.get(DocumentDeletion, document["id"])
        assert outbox is not None
        assert outbox.status == "PENDING"
        assert outbox.last_error["error_code"] == "STORAGE_DELETE_FAILED"
    assert Path(source_path).is_file()

    monkeypatch.setattr(deletion_jobs, "remove_source", original_remove_source)
    completed = client.delete(f"/api/documents/{document['id']}")
    assert completed.status_code == 200
    assert not Path(source_path).exists()
    with session_factory() as db:
        assert db.get(DocumentDeletion, document["id"]).status == "COMPLETED"


def test_delete_vector_failure_keeps_durable_cleanup_retry(api_client, monkeypatch):
    client, session_factory, _engine, _main, _auth, _providers = api_client
    from app import deletion_jobs

    upload = client.post(
        "/api/documents/upload",
        files=[("files", ("vector-failure.txt", b"Policy PL-779 is active.", "text/plain"))],
    )
    document = upload.json()["results"][0]
    with session_factory() as db:
        source_path = db.get(Document, document["id"]).source_path

    monkeypatch.setattr(deletion_jobs.retriever, "delete_document", lambda _id: False)
    failed = client.delete(f"/api/documents/{document['id']}")
    assert failed.status_code == 202
    with session_factory() as db:
        outbox = db.get(DocumentDeletion, document["id"])
        assert outbox.status == "PENDING"
        assert outbox.last_error["error_code"] == "VECTOR_DELETE_FAILED"
        assert db.get(Document, document["id"]) is None
    assert Path(source_path).is_file()

    monkeypatch.setattr(deletion_jobs.retriever, "delete_document", lambda _id: True)
    with session_factory() as db:
        outbox = db.get(DocumentDeletion, document["id"])
        outbox.next_attempt_at = utc_now() - timedelta(seconds=1)
        db.commit()
    recovered = deletion_jobs.recover_document_deletions()
    assert recovered == {"completed": 1, "pending": 0, "failed": 0}
    with session_factory() as db:
        assert db.get(DocumentDeletion, document["id"]).status == "COMPLETED"
    assert not Path(source_path).exists()
    assert client.delete(f"/api/documents/{document['id']}").status_code == 200


def test_exhausted_deletion_can_be_safely_retried(api_client, monkeypatch):
    client, session_factory, _engine, _main, _auth, _providers = api_client
    from app import deletion_jobs

    upload = client.post(
        "/api/documents/upload",
        files=[("files", ("exhausted-delete.txt", b"Policy PL-781 is active.", "text/plain"))],
    )
    document_id = upload.json()["results"][0]["id"]
    with session_factory() as db:
        source_path = db.get(Document, document_id).source_path

    monkeypatch.setattr(deletion_jobs.retriever, "delete_document", lambda _id: False)
    first = client.delete(f"/api/documents/{document_id}")
    assert first.status_code == 202
    for attempt in range(2, 6):
        with session_factory() as db:
            deletion = db.get(DocumentDeletion, document_id)
            deletion.next_attempt_at = utc_now() - timedelta(seconds=1)
            db.commit()
        result = deletion_jobs.process_document_deletion(document_id)
        expected_status = "FAILED" if attempt == 5 else "PENDING"
        assert result["status"] == expected_status

    with session_factory() as db:
        deletion = db.get(DocumentDeletion, document_id)
        assert deletion.status == "FAILED"
        assert deletion.attempts == 5
        assert db.get(Document, document_id) is None
    assert Path(source_path).is_file()

    monkeypatch.setattr(deletion_jobs.retriever, "delete_document", lambda _id: True)
    retried = client.delete(f"/api/documents/{document_id}")
    assert retried.status_code == 200
    with session_factory() as db:
        deletion = db.get(DocumentDeletion, document_id)
        assert deletion.status == "COMPLETED"
        assert deletion.attempts == 1
        assert db.get(Document, document_id) is None
    assert not Path(source_path).exists()


def test_delete_graph_transaction_failure_restores_database_and_memory(api_client, monkeypatch):
    client, session_factory, _engine, _main, _auth, _providers = api_client
    from app import deletion_jobs
    from app.state import state

    upload = client.post(
        "/api/documents/upload",
        files=[("files", ("graph-failure.txt", b"Claim CLM-778 is assigned to Northwind.", "text/plain"))],
    )
    document = upload.json()["results"][0]
    graph_before = set(state.graph.nodes)
    remove_graph = deletion_jobs.remove_document_graph

    def remove_then_fail(db, document_id):
        remove_graph(db, document_id)
        raise RuntimeError("sensitive graph backend diagnostic")

    monkeypatch.setattr(deletion_jobs, "remove_document_graph", remove_then_fail)
    response = client.delete(f"/api/documents/{document['id']}")

    assert response.status_code == 503
    with session_factory() as db:
        assert db.get(Document, document["id"]) is not None
        assert db.get(DocumentDeletion, document["id"]) is None
    assert set(state.graph.nodes) == graph_before


def test_delete_database_commit_failure_preserves_document(api_client, monkeypatch):
    client, session_factory, _engine, _main, _auth, _providers = api_client
    from sqlalchemy.orm import Session

    upload = client.post(
        "/api/documents/upload",
        files=[("files", ("commit-failure.txt", b"Policy PL-780 is active.", "text/plain"))],
    )
    document = upload.json()["results"][0]
    original_commit = Session.commit

    def fail_deletion_commit(session):
        if any(isinstance(item, DocumentDeletion) for item in session.new):
            raise RuntimeError("database commit failed")
        return original_commit(session)

    monkeypatch.setattr(Session, "commit", fail_deletion_commit)
    response = client.delete(f"/api/documents/{document['id']}")

    assert response.status_code == 503
    with session_factory() as db:
        assert db.get(Document, document["id"]) is not None
        assert db.get(DocumentDeletion, document["id"]) is None


def test_workflow_unexpected_failure_is_persisted_without_exposing_exception(
    api_client, monkeypatch, caplog
):
    client, session_factory, _engine, main, _auth, _providers = api_client

    def fail_workflow(*_args, **_kwargs):
        raise RuntimeError("private document content and credentials")

    monkeypatch.setattr(main, "run_workflow", fail_workflow)
    response = client.post("/api/workflow/run", json={"question": "What is in this file?"})

    assert response.status_code == 500
    assert response.json()["detail"] == {
        "code": "workflow_failed",
        "message": "Workflow execution failed.",
    }
    with session_factory() as db:
        run = db.scalar(select(WorkflowRun))
        assert run.status == "FAILED"
        assert run.error == "Workflow execution failed."
        assert run.error_code == "workflow_failed"
        assert run.error_type == "RuntimeError"
    assert "private document content and credentials" not in caplog.text


def test_workflow_failure_recording_database_outage_is_recovered_later(
    api_client, monkeypatch
):
    client, session_factory, _engine, main, _auth, _providers = api_client
    from app import workflow_runs
    import app.workflow_runs as workflow_module

    monkeypatch.setattr(
        main,
        "run_workflow",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("internal detail")),
    )
    original_record = workflow_module.record_workflow_failure

    def fail_failure_record(run_id, exc):
        configured_factory = workflow_runs.database.SessionLocal
        workflow_runs.database.SessionLocal = lambda: (_ for _ in ()).throw(
            RuntimeError("database secret diagnostic")
        )
        try:
            return original_record(run_id, exc)
        finally:
            workflow_runs.database.SessionLocal = configured_factory

    monkeypatch.setattr(main, "record_workflow_failure", fail_failure_record)
    response = client.post("/api/workflow/run", json={"question": "What is in this file?"})
    assert response.status_code == 500
    with session_factory() as db:
        run = db.scalar(select(WorkflowRun))
        assert run.status == "PROCESSING"

    assert workflow_runs.recover_stale_workflows(stale_after_seconds=-1) == 1
    with session_factory() as db:
        run = db.scalar(select(WorkflowRun))
        assert run.status == "FAILED"
        assert run.error_code == "workflow_interrupted"
        assert run.error_type == "RecoveryTimeout"


def test_workflow_can_be_retried_after_safe_failure(api_client, monkeypatch):
    client, session_factory, _engine, main, _auth, _providers = api_client
    calls = 0

    def fail_once(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("first execution failed")
        return {"trace": [], "answer": "retry succeeded"}

    monkeypatch.setattr(main, "run_workflow", fail_once)
    first = client.post("/api/workflow/run", json={"question": "Retry this workflow"})
    second = client.post("/api/workflow/run", json={"question": "Retry this workflow"})

    assert first.status_code == 500
    assert second.status_code == 200
    with session_factory() as db:
        statuses = db.scalars(select(WorkflowRun.status)).all()
        assert sorted(statuses) == ["COMPLETED", "FAILED"]


def test_workflow_heartbeat_renews_long_running_run(api_client, monkeypatch):
    _client, session_factory, _engine, _main, _auth, _providers = api_client
    from app import workflow_runs

    monkeypatch.setattr(workflow_runs, "WORKFLOW_HEARTBEAT_SECONDS", 0.01)
    initial = utc_now() - timedelta(hours=2)
    run = WorkflowRun(
        id="long-running-heartbeat",
        question="long-running workflow",
        status="PROCESSING",
        created_at=initial,
        heartbeat_at=initial,
    )
    with session_factory() as db:
        db.add(run)
        db.commit()
        initial_heartbeat = db.get(WorkflowRun, run.id).heartbeat_at

    with workflow_runs.workflow_heartbeat(run.id):
        time.sleep(0.12)
        with session_factory() as db:
            active = db.get(WorkflowRun, run.id)
            assert active.status == "PROCESSING"
            assert active.heartbeat_at.replace(
                tzinfo=initial_heartbeat.tzinfo
            ) > initial_heartbeat
        assert workflow_runs.recover_stale_workflows(stale_after_seconds=0.08) == 0

    with session_factory() as db:
        assert db.get(WorkflowRun, run.id).status == "PROCESSING"


def test_long_running_workflow_is_not_marked_stale(api_client, monkeypatch):
    client, session_factory, _engine, main, _auth, _providers = api_client
    from app import workflow_runs

    monkeypatch.setattr(workflow_runs, "WORKFLOW_HEARTBEAT_SECONDS", 0.01)

    def long_run(*_args, **_kwargs):
        time.sleep(0.15)
        assert workflow_runs.recover_stale_workflows(stale_after_seconds=0.08) == 0
        return {"trace": [], "answer": "finished"}

    monkeypatch.setattr(main, "run_workflow", long_run)
    response = client.post("/api/workflow/run", json={"question": "long-running workflow"})

    assert response.status_code == 200
    with session_factory() as db:
        run = db.scalar(select(WorkflowRun))
        assert run.status == "COMPLETED"


def test_genuinely_stale_workflow_is_recovered(api_client):
    _client, session_factory, _engine, _main, _auth, _providers = api_client
    from app import workflow_runs

    stale = utc_now() - timedelta(hours=2)
    run = WorkflowRun(
        id="genuinely-stale-workflow",
        question="interrupted workflow",
        status="PROCESSING",
        created_at=stale,
        heartbeat_at=stale,
    )
    with session_factory() as db:
        db.add(run)
        db.commit()

    assert workflow_runs.recover_stale_workflows() == 1
    with session_factory() as db:
        recovered = db.get(WorkflowRun, run.id)
        assert recovered.status == "FAILED"
        assert recovered.error_code == "workflow_interrupted"
        assert recovered.error_type == "RecoveryTimeout"


def test_api_rate_limit_returns_retryable_error(api_client, monkeypatch):
    client, _session_factory, _engine, main, _auth, _providers = api_client
    monkeypatch.setattr(main, "RATE_LIMIT_PER_MINUTE", 1)
    status = client.get("/api/llm/status")
    assert status.status_code == 200
    assert status.json()["auth_required"] is False
    limited = client.get("/api/llm/status")
    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "60"


def test_evaluation_api_defaults_off_and_validates_provider_opt_in(api_client, monkeypatch):
    client, _session_factory, _engine, main, _auth, _providers = api_client
    import app.evaluation as evaluation

    provider_modes = []

    def fake_evaluation(*_args, **kwargs):
        provider_modes.append(kwargs["use_provider"])
        return {"metrics": {"methodology": "test"}, "results": []}

    monkeypatch.setattr(evaluation, "run_evaluation", fake_evaluation)
    versioned_dataset = {
        "dataset_id": "provider-opt-in-test",
        "version": "1.0",
        "schema_version": 1,
        "chunks": [],
        "examples": [{"question": "What is in this source?"}],
    }

    default_run = client.post("/api/evaluation/run", json=versioned_dataset)
    opted_in_run = client.post(
        "/api/evaluation/run",
        json=versioned_dataset,
        headers={"X-Evaluation-Provider-Opt-In": "true"},
    )
    invalid_opt_in = client.post(
        "/api/evaluation/run",
        json=versioned_dataset,
        headers={"X-Evaluation-Provider-Opt-In": "yes"},
    )

    assert default_run.status_code == 200
    assert opted_in_run.status_code == 200
    assert invalid_opt_in.status_code == 422
    assert provider_modes == [False, True]

    saved = client.post("/api/evaluation/golden", json=[{
        "question": "What is in this source?",
        "dataset_version": "provider-opt-in-saved-v1",
    }])
    assert saved.status_code == 201
    default_saved_run = client.post("/api/evaluation/run-golden")
    opted_in_saved_run = client.post(
        "/api/evaluation/run-golden",
        headers={"X-Evaluation-Provider-Opt-In": "true"},
    )

    assert default_saved_run.status_code == 200
    assert opted_in_saved_run.status_code == 200
    assert provider_modes == [False, True, False, True]

    preflight = client.options(
        "/api/evaluation/run",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-evaluation-provider-opt-in",
        },
    )
    assert preflight.status_code == 200
    assert "x-evaluation-provider-opt-in" in preflight.headers[
        "access-control-allow-headers"
    ].lower()


def test_evaluation_judge_skips_provider_without_opt_in(api_client, monkeypatch):
    client, _session_factory, _engine, main, _auth, _providers = api_client
    answer_provider_modes = []
    judge_calls = []

    def fake_answer(*_args, use_provider, **_kwargs):
        answer_provider_modes.append(use_provider)
        return "A local answer.", (
            "provider_answer" if use_provider else "local_extractive_provider_disabled"
        )

    def fake_judge(*_args, **_kwargs):
        judge_calls.append(True)
        return {
            "score": 4,
            "faithfulness_score": 4,
            "relevance_score": 4,
            "reason": "Mocked test result.",
            "method": "mocked",
        }

    monkeypatch.setattr(main.retriever, "search", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(main, "generate_answer", fake_answer)
    monkeypatch.setattr(main, "judge_answer", fake_judge)
    payload = {"question": "What is in this source?"}

    offline = client.post("/api/evaluation/judge", json=payload)
    opted_in = client.post(
        "/api/evaluation/judge",
        json=payload,
        headers={"X-Evaluation-Provider-Opt-In": "true"},
    )

    assert offline.status_code == 200
    assert offline.json()["judge"]["method"] == "not_run"
    assert offline.json()["mode"] == "local_extractive_provider_disabled"
    assert opted_in.status_code == 200
    assert opted_in.json()["judge"]["method"] == "mocked"
    assert answer_provider_modes == [False, True]
    assert judge_calls == [True]


def test_golden_dataset_and_human_evaluation_are_persisted(api_client):
    client, session_factory, _engine, _main, _auth, _providers = api_client
    assert client.post("/api/evaluation/run-golden").status_code == 422
    with session_factory() as db:
        db.add(Document(
            id="claim-812",
            owner_id=None,
            filename="claim-812.txt",
        ))
        db.add(DocumentChunk(
            id="claim-812-chunk-0",
            document_id="claim-812",
            owner_id=None,
            chunk_index=0,
            text="Claim CLM-812 is linked to Policy POL-812.",
        ))
        db.commit()
    saved = client.post("/api/evaluation/golden", json=[{
        "question": "Which claim appears in the source?",
        "expected_answer": "CLM-812",
        "expected_keywords": ["CLM-812"],
        "expected_entities": ["CLM-812"],
        "expected_extracted_entities": [
            {"name": "CLM-812", "type": "CLAIM"},
            {"name": "POL-812", "type": "POLICY"},
        ],
        "expected_relationships": [
            {"source": "CLM-812", "relation": "LINKED_TO", "target": "POL-812"},
        ],
        "relevant_document_ids": [],
        "relevant_chunk_ids": ["claim-812-chunk-0"],
        "extraction_text": "Claim CLM-812 is linked to Policy POL-812.",
        "evaluate_extraction": True,
        "dataset_version": "fixture-v1",
    }])
    assert saved.status_code == 201
    saved_example = client.get("/api/evaluation/golden").json()[0]
    assert saved_example["id"] == saved.json()["ids"][0]
    assert saved_example["dataset_version"] == "fixture-v1"
    assert saved_example["expected_relationships"][0]["relation"] == "LINKED_TO"
    assert saved_example["relevant_chunk_ids"] == ["claim-812-chunk-0"]
    run = client.post("/api/evaluation/run-golden")
    assert run.status_code == 200
    assert run.json()["metrics"]["methodology"]
    assert run.json()["metrics"]["dataset_version"] == "saved-examples/fixture-v1"
    assert run.json()["metrics"]["extraction_entity_f1"] == 1
    assert run.json()["metrics"]["relationship_f1"] == 1
    assert run.json()["metrics"]["retrieval_precision_at_k"] == 0.2
    feedback = client.post("/api/evaluation/human", json={
        "evaluation_run_id": run.json()["id"],
        "relevance": 4,
        "faithfulness": 3,
        "comments": "Reviewed by a human evaluator.",
    })
    assert feedback.status_code == 201
    assert client.get("/api/evaluation/human").json()[0]["faithfulness"] == 3


def test_first_class_golden_dataset_lifecycle_and_selected_run(
    api_client,
    monkeypatch,
):
    client, session_factory, _engine, _main, _auth, _providers = api_client
    with session_factory() as db:
        db.add(Document(
            id="dataset-document",
            owner_id=None,
            filename="dataset.txt",
        ))
        db.add(DocumentChunk(
            id="dataset-chunk",
            document_id="dataset-document",
            owner_id=None,
            chunk_index=0,
            text="Claim CLM-901 is active.",
        ))
        db.commit()

    created = client.post(
        "/api/evaluation/datasets",
        json={"name": "Claims baseline"},
    )
    assert created.status_code == 201
    dataset_id = created.json()["id"]

    listed = client.get("/api/evaluation/datasets")
    assert listed.status_code == 200
    assert listed.json()[0]["id"] == dataset_id
    assert client.get(f"/api/evaluation/datasets/{dataset_id}").status_code == 200

    version = client.post(
        f"/api/evaluation/datasets/{dataset_id}/versions",
        json={
            "version": "1.0.0",
            "schema_version": 1,
            "chunk_ids": ["dataset-chunk"],
            "examples": [{
                "question": "What is the claim status?",
                "expected_keywords": ["active"],
                "relevant_chunk_ids": ["dataset-chunk"],
            }],
        },
    )
    assert version.status_code == 201
    assert version.json()["status"] == "draft"
    assert version.json()["chunks"][0]["id"] == "dataset-chunk"

    renamed = client.patch(
        f"/api/evaluation/datasets/{dataset_id}",
        json={"name": "Claims regression"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["name"] == "Claims regression"

    publish = client.post(
        f"/api/evaluation/datasets/{dataset_id}/versions/1.0.0/publish",
    )
    assert publish.status_code == 200
    assert publish.json()["status"] == "published"

    import app.evaluation as evaluation

    observed = {}

    def fake_run(dataset, chunks=None, owner_id=None, dataset_version=None, use_provider=False):
        observed.update(
            dataset=dataset,
            chunks=chunks,
            owner_id=owner_id,
            dataset_version=dataset_version,
            use_provider=use_provider,
        )
        return {
            "metrics": {
                "methodology": "first-class-dataset-test",
                "dataset_version": dataset_version,
            },
            "results": [],
        }

    monkeypatch.setattr(evaluation, "run_evaluation", fake_run)
    run = client.post(
        f"/api/evaluation/datasets/{dataset_id}/versions/1.0.0/run",
    )
    assert run.status_code == 200
    assert observed["chunks"][0]["id"] == "dataset-chunk"
    assert observed["owner_id"] is None
    assert observed["dataset_version"] == f"{dataset_id}@1.0.0"

    with session_factory() as db:
        dataset = db.get(GoldenDataset, dataset_id)
        version_row = db.scalar(
            select(GoldenDatasetVersion).where(
                GoldenDatasetVersion.dataset_id == dataset_id,
                GoldenDatasetVersion.version == "1.0.0",
            )
        )
        stored_run = db.get(EvaluationRun, run.json()["id"])
        assert dataset is not None
        assert version_row is not None
        assert stored_run.dataset_id == dataset_id
        assert stored_run.dataset_name == "Claims regression"
        assert stored_run.dataset_version == f"{dataset_id}@1.0.0"
        assert stored_run.schema_version == 1
        assert stored_run.dataset_version_id == version_row.id

    history = client.get("/api/evaluation/history")
    assert history.status_code == 200
    assert history.json()[0]["dataset_id"] == dataset_id
    assert history.json()[0]["dataset_version"] == f"{dataset_id}@1.0.0"

    deleted = client.delete(f"/api/evaluation/datasets/{dataset_id}")
    assert deleted.status_code == 200
    assert client.get(f"/api/evaluation/datasets/{dataset_id}").status_code == 404


def test_first_class_golden_dataset_example_crud_and_published_immutability(
    api_client,
):
    client, _session_factory, _engine, _main, _auth, _providers = api_client
    dataset_id = client.post(
        "/api/evaluation/datasets",
        json={"name": "Editable dataset"},
    ).json()["id"]
    version = client.post(
        f"/api/evaluation/datasets/{dataset_id}/versions",
        json={
            "version": "1.0.0",
            "schema_version": 1,
            "chunk_ids": [],
            "examples": [{
                "question": "What is the source?",
            }],
        },
    )
    assert version.status_code == 201
    example_id = version.json()["examples"][0]["id"]

    updated = client.patch(
        f"/api/evaluation/datasets/{dataset_id}/versions/1.0.0/examples/{example_id}",
        json={
            "question": "What is the updated source?",
            "expected_keywords": ["updated"],
        },
    )
    assert updated.status_code == 200
    assert updated.json()["question"] == "What is the updated source?"

    created = client.post(
        f"/api/evaluation/datasets/{dataset_id}/versions/1.0.0/examples",
        json={"question": "What is another source?"},
    )
    assert created.status_code == 201

    deleted = client.delete(
        f"/api/evaluation/datasets/{dataset_id}/versions/1.0.0/examples/"
        f"{created.json()['id']}"
    )
    assert deleted.status_code == 200

    publish = client.post(
        f"/api/evaluation/datasets/{dataset_id}/versions/1.0.0/publish",
    )
    assert publish.status_code == 200
    immutable = client.patch(
        f"/api/evaluation/datasets/{dataset_id}/versions/1.0.0/examples/{example_id}",
        json={"question": "Should not update."},
    )
    assert immutable.status_code == 409


def test_first_class_golden_dataset_routes_enforce_owner_scope(
    api_client,
    monkeypatch,
):
    client, session_factory, _engine, main, auth, _providers = api_client
    owner_headers = _register_authenticated_user(
        client,
        monkeypatch,
        main,
        auth,
        "dataset-owner@example.test",
    )
    other_headers = _register_authenticated_user(
        client,
        monkeypatch,
        main,
        auth,
        "dataset-other@example.test",
    )
    with session_factory() as db:
        other_user = db.scalar(
            select(User).where(User.email == "dataset-other@example.test")
        )
        db.add(Document(
            id="other-owner-dataset-document",
            owner_id=other_user.id,
            filename="other-owner.txt",
        ))
        db.add(DocumentChunk(
            id="other-owner-dataset-chunk",
            document_id="other-owner-dataset-document",
            owner_id=other_user.id,
            chunk_index=0,
            text="Private other-owner source.",
        ))
        db.commit()

    created = client.post(
        "/api/evaluation/datasets",
        headers=owner_headers,
        json={"name": "Owner-only dataset"},
    )
    assert created.status_code == 201
    dataset_id = created.json()["id"]

    assert client.get(
        "/api/evaluation/datasets",
        headers=other_headers,
    ).json() == []
    assert client.get(
        f"/api/evaluation/datasets/{dataset_id}",
        headers=other_headers,
    ).status_code == 404
    assert client.post(
        f"/api/evaluation/datasets/{dataset_id}/versions",
        headers=other_headers,
        json={
            "version": "1.0.0",
            "schema_version": 1,
            "chunk_ids": [],
            "examples": [{"question": "What is the source?"}],
        },
    ).status_code == 404

    owner_version = client.post(
        f"/api/evaluation/datasets/{dataset_id}/versions",
        headers=owner_headers,
        json={
            "version": "1.0.0",
            "schema_version": 1,
            "chunk_ids": ["other-owner-dataset-chunk"],
            "examples": [{"question": "What is the source?"}],
        },
    )
    assert owner_version.status_code == 422

    assert client.post(
        f"/api/evaluation/datasets/{dataset_id}/versions/1.0.0/run",
        headers=other_headers,
    ).status_code == 404


def test_saved_golden_dataset_rejects_conflicting_relevance_references(api_client):
    client, session_factory, _engine, _main, _auth, _providers = api_client
    with session_factory() as db:
        db.add_all([
            Document(
                id="saved-relevance-doc-a",
                owner_id=None,
                filename="doc-a.txt",
            ),
            Document(
                id="saved-relevance-doc-b",
                owner_id=None,
                filename="doc-b.txt",
            ),
            DocumentChunk(
                id="saved-relevance-chunk-a",
                document_id="saved-relevance-doc-a",
                owner_id=None,
                chunk_index=0,
                text="Document A source content.",
            ),
            DocumentChunk(
                id="saved-relevance-chunk-b",
                document_id="saved-relevance-doc-b",
                owner_id=None,
                chunk_index=0,
                text="Document B source content.",
            ),
        ])
        db.commit()

    saved = client.post("/api/evaluation/golden", json=[{
        "question": "Which source is relevant?",
        "relevant_document_ids": ["saved-relevance-doc-a"],
        "relevant_chunk_ids": ["saved-relevance-chunk-b"],
        "dataset_version": "saved-reference-v1",
    }])
    assert saved.status_code == 201

    run = client.post("/api/evaluation/run-golden")

    assert run.status_code == 422
    assert run.json()["detail"]["code"] == "invalid_dataset"
    assert any(
        "outside its relevant documents" in error["msg"]
        for error in run.json()["detail"]["errors"]
    )
    with session_factory() as db:
        assert db.scalar(select(EvaluationRun)) is None


def test_saved_golden_dataset_cannot_resolve_another_users_chunk(
    api_client, monkeypatch
):
    client, session_factory, _engine, main, auth, _providers = api_client
    owner_headers = _register_authenticated_user(
        client, monkeypatch, main, auth, "saved-dataset-owner@example.test"
    )
    _register_authenticated_user(
        client, monkeypatch, main, auth, "saved-dataset-other@example.test"
    )
    with session_factory() as db:
        other_user = db.scalar(select(User).where(
            User.email == "saved-dataset-other@example.test"
        ))
        db.add(Document(
            id="other-owner-document",
            owner_id=other_user.id,
            filename="other-owner.txt",
        ))
        db.add(DocumentChunk(
            id="other-owner-chunk",
            document_id="other-owner-document",
            owner_id=other_user.id,
            chunk_index=0,
            text="Private other-owner source content.",
        ))
        db.commit()

    saved = client.post(
        "/api/evaluation/golden",
        headers=owner_headers,
        json=[{
            "question": "What does the referenced source contain?",
            "relevant_chunk_ids": ["other-owner-chunk"],
            "dataset_version": "owner-scope-v1",
        }],
    )
    assert saved.status_code == 201

    import app.evaluation as evaluation
    calls = []
    monkeypatch.setattr(
        evaluation,
        "run_evaluation",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    run = client.post("/api/evaluation/run-golden", headers=owner_headers)

    assert run.status_code == 422
    assert run.json()["detail"]["code"] == "invalid_dataset"
    assert calls == []
    with session_factory() as db:
        assert db.scalar(select(EvaluationRun)) is None


def test_human_evaluation_validates_run_ownership_and_allows_null_run(
    api_client, monkeypatch
):
    client, session_factory, _engine, main, auth, _providers = api_client
    owner_headers = _register_authenticated_user(
        client, monkeypatch, main, auth, "evaluation-owner@example.test"
    )
    _register_authenticated_user(
        client, monkeypatch, main, auth, "evaluation-other@example.test"
    )

    with session_factory() as db:
        owner = db.scalar(select(User).where(User.email == "evaluation-owner@example.test"))
        other = db.scalar(select(User).where(User.email == "evaluation-other@example.test"))
        owner_id = owner.id
        db.add_all([
            EvaluationRun(
                id="owner-evaluation-run",
                owner_id=owner.id,
                metrics={},
                results=[],
                methodology="test",
            ),
            EvaluationRun(
                id="other-evaluation-run",
                owner_id=other.id,
                metrics={},
                results=[],
                methodology="test",
            ),
        ])
        db.commit()

    payload = {"relevance": 4, "faithfulness": 3, "comments": "Reviewed."}
    owner_response = client.post(
        "/api/evaluation/human",
        json={**payload, "evaluation_run_id": "owner-evaluation-run"},
        headers=owner_headers,
    )
    cross_user_response = client.post(
        "/api/evaluation/human",
        json={**payload, "evaluation_run_id": "other-evaluation-run"},
        headers=owner_headers,
    )
    nonexistent_response = client.post(
        "/api/evaluation/human",
        json={**payload, "evaluation_run_id": "missing-evaluation-run"},
        headers=owner_headers,
    )
    null_run_response = client.post(
        "/api/evaluation/human",
        json={**payload, "evaluation_run_id": None},
        headers=owner_headers,
    )

    assert owner_response.status_code == 201
    assert cross_user_response.status_code == 404
    assert nonexistent_response.status_code == 404
    assert cross_user_response.json() == nonexistent_response.json()
    assert null_run_response.status_code == 201
    with session_factory() as db:
        stored = db.scalars(select(HumanEvaluation).order_by(HumanEvaluation.id)).all()
        assert len(stored) == 2
        assert {item.evaluation_run_id for item in stored} == {
            "owner-evaluation-run",
            None,
        }
        assert {item.evaluator_user_id for item in stored} == {owner_id}


def test_versioned_evaluation_api_uses_shared_schema_and_ignores_client_owner_id(
    api_client, monkeypatch
):
    client, _session_factory, _engine, _main, _auth, _providers = api_client
    import app.evaluation as evaluation

    observed = {}

    def fake_run(dataset, chunks=None, owner_id=None, dataset_version=None, use_provider=False):
        observed.update(
            dataset=dataset,
            chunks=chunks,
            owner_id=owner_id,
            dataset_version=dataset_version,
            use_provider=use_provider,
        )
        return {
            "metrics": {
                "methodology": "schema-test",
                "dataset_version": dataset_version,
            },
            "results": [],
        }

    monkeypatch.setattr(evaluation, "run_evaluation", fake_run)
    response = client.post("/api/evaluation/run", json={
        "dataset_id": "claims-regression",
        "version": "2.0.0",
        "schema_version": 1,
        "chunks": [{
            "id": "claim-814-chunk-0",
            "document_id": "claim-814",
            "filename": "claim-814.txt",
            "chunk_index": 0,
            "text": "Claim CLM-814 is active.",
            "owner_id": "client-selected-owner",
        }],
        "examples": [{
            "question": "Which claim is active?",
            "relevant_document_ids": ["claim-814"],
            "relevant_chunk_ids": ["claim-814-chunk-0"],
        }],
    })

    assert response.status_code == 200
    assert observed["chunks"][0]["id"] == "claim-814-chunk-0"
    assert "owner_id" not in observed["chunks"][0]
    assert observed["dataset_version"] == "claims-regression@2.0.0"
    assert observed["use_provider"] is False
    assert response.json()["metrics"]["dataset_version"] == "claims-regression@2.0.0"


def test_evaluation_api_rejects_mixed_legacy_and_versioned_payloads(api_client):
    client, _session_factory, _engine, _main, _auth, _providers = api_client
    response = client.post("/api/evaluation/run", json={
        "dataset": [{"question": "Legacy question?"}],
        "dataset_version": "legacy-v1",
        "dataset_id": "versioned-dataset",
        "version": "1.0.0",
        "schema_version": 1,
        "chunks": [],
        "examples": [{"question": "Versioned question?"}],
    })

    assert response.status_code == 422
    assert "Do not mix legacy and versioned" in str(response.json()["detail"])


def test_evaluation_api_rejects_invalid_internal_references(api_client):
    client, _session_factory, _engine, _main, _auth, _providers = api_client
    response = client.post("/api/evaluation/run", json={
        "dataset_id": "claims-regression",
        "version": "1.0.0",
        "schema_version": 1,
        "chunks": [],
        "examples": [{
            "question": "Which claim is active?",
            "relevant_chunk_ids": ["missing-chunk"],
        }],
    })

    assert response.status_code == 422
    assert any(
        "references chunk IDs" in error["msg"]
        for error in response.json()["detail"]
    )


def test_evaluation_api_accepts_versioned_chunks_and_extraction_labels(api_client):
    client, _session_factory, _engine, _main, _auth, _providers = api_client
    response = client.post("/api/evaluation/run", json={
        "dataset_version": "api-fixture@1.0.0",
        "chunks": [{
            "id": "claim-813-chunk-0",
            "document_id": "claim-813",
            "filename": "claim-813.txt",
            "chunk_index": 0,
            "text": "Claim CLM-813 is linked to Policy POL-813.",
        }],
        "dataset": [{
            "question": "Which claim is linked to the policy?",
            "expected_keywords": ["CLM-813"],
            "expected_entities": ["CLM-813"],
            "expected_extracted_entities": [
                {"name": "CLM-813", "type": "CLAIM"},
                {"name": "POL-813", "type": "POLICY"},
            ],
            "expected_relationships": [
                {"source": "CLM-813", "relation": "LINKED_TO", "target": "POL-813"},
            ],
            "relevant_document_ids": ["claim-813"],
            "relevant_chunk_ids": ["claim-813-chunk-0"],
            "extraction_text": "Claim CLM-813 is linked to Policy POL-813.",
            "evaluate_extraction": True,
            "top_k": 5,
        }],
    })
    assert response.status_code == 200
    payload = response.json()
    assert payload["metrics"]["dataset_version"] == "api-fixture@1.0.0"
    assert payload["metrics"]["extraction_entity_f1"] == 1
    assert payload["metrics"]["relationship_f1"] == 1
    assert payload["metrics"]["retrieval_precision_at_5"] == 0.2
    assert payload["results"][0]["retrieved_sources"][0]["chunk_id"] == "claim-813-chunk-0"


def test_evaluation_labels_unavailable_ground_truth_metrics_as_null():
    result = run_evaluation([{"question": "Where is it?", "expected_answer": "", "expected_keywords": []}], chunks=[])
    assert result["metrics"]["precision"] is None
    assert result["metrics"]["retrieval_precision_at_5"] is None
    assert "heuristic" in result["metrics"]["methodology"]
    assert "not semantic correctness" in result["metrics"]["methodology"]


def test_run_evaluation_is_provider_free_by_default_even_when_configured(monkeypatch):
    import app.evaluation as evaluation

    chunk = {
        "id": "offline-chunk",
        "document_id": "offline-document",
        "filename": "offline.txt",
        "chunk_index": 0,
        "text": "Claim CLM-901 is active.",
        "score": 1.0,
    }

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("A paid provider helper was called without opt-in.")

    monkeypatch.setattr(type(evaluation.provider), "configured", property(lambda _self: True))
    monkeypatch.setattr(evaluation.provider, "answer", fail_if_called)
    monkeypatch.setattr(evaluation.provider, "structured", fail_if_called)
    monkeypatch.setattr(evaluation, "judge_answer", fail_if_called)
    monkeypatch.setattr(evaluation.retriever, "search", lambda *_args, **_kwargs: [chunk])

    result = evaluation.run_evaluation(
        [{
            "question": "What is the claim status?",
            "expected_keywords": ["active"],
            "extraction_text": "Claim CLM-901 is active.",
            "evaluate_extraction": True,
        }],
        chunks=[{key: value for key, value in chunk.items() if key != "score"}],
    )

    execution = result["metrics"]["provider_execution"]
    assert execution["opted_in"] is False
    assert execution["provider_configured"] is True
    assert execution["answer_generation_modes"] == ["local_extractive_provider_disabled"]
    assert execution["structured_extraction_statuses"] == [
        "skipped_opt_in_required_local_heuristic_used"
    ]
    assert execution["llm_judge_status"] == "not_run"
    assert result["results"][0]["llm_judge"]["method"] == "not_run"
    assert result["results"][0]["extraction"]["metadata"]["provider_stage_status"] == (
        "skipped_opt_in_required_local_heuristic_used"
    )


def test_run_evaluation_explicit_opt_in_uses_provider_stages_without_live_calls(monkeypatch):
    import app.evaluation as evaluation

    chunk = {
        "id": "opted-in-chunk",
        "document_id": "opted-in-document",
        "filename": "opted-in.txt",
        "chunk_index": 0,
        "text": "Claim CLM-902 is active.",
        "score": 1.0,
    }
    stage_calls = []
    monkeypatch.setattr(type(evaluation.provider), "configured", property(lambda _self: True))
    monkeypatch.setattr(evaluation.retriever, "search", lambda *_args, **_kwargs: [chunk])

    def fake_answer(*_args, use_provider, **_kwargs):
        stage_calls.append(("answer", use_provider))
        return "Claim CLM-902 is active.", "mock_provider_answer"

    def fake_extract(*_args, use_provider, **_kwargs):
        stage_calls.append(("extraction", use_provider))
        return {
            "entities": [],
            "relationships": [],
            "metadata": {"extraction_mode": "fixture_structured"},
        }

    def fake_judge(*_args, **_kwargs):
        stage_calls.append(("judge", True))
        return {
            "score": 4,
            "faithfulness_score": 4,
            "relevance_score": 4,
            "reason": "Mocked test result.",
            "method": "mock_provider_judge",
        }

    monkeypatch.setattr(evaluation, "generate_answer", fake_answer)
    monkeypatch.setattr(evaluation, "generate_structured_extract", fake_extract)
    monkeypatch.setattr(evaluation, "judge_answer", fake_judge)

    result = evaluation.run_evaluation(
        [{
            "question": "What is the claim status?",
            "expected_keywords": ["active"],
            "extraction_text": "Claim CLM-902 is active.",
            "evaluate_extraction": True,
        }],
        chunks=[{key: value for key, value in chunk.items() if key != "score"}],
        use_provider=True,
    )

    assert stage_calls == [("answer", True), ("extraction", True), ("judge", True)]
    assert result["metrics"]["provider_execution"]["opted_in"] is True
    assert result["metrics"]["provider_execution"]["structured_extraction_statuses"] == [
        "completed"
    ]
    assert result["metrics"]["provider_execution"]["llm_judge_status"] == "calculated"


def test_run_evaluation_with_provider_opt_in_but_unconfigured_provider_stays_local(monkeypatch):
    import app.evaluation as evaluation

    chunk = {
        "id": "unconfigured-chunk",
        "document_id": "unconfigured-document",
        "filename": "unconfigured.txt",
        "chunk_index": 0,
        "text": "Claim CLM-903 is active.",
        "score": 1.0,
    }

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("A provider request was attempted while unconfigured.")

    monkeypatch.setattr(type(evaluation.provider), "configured", property(lambda _self: False))
    monkeypatch.setattr(evaluation.provider, "answer", fail_if_called)
    monkeypatch.setattr(evaluation.provider, "structured", fail_if_called)
    monkeypatch.setattr(evaluation.retriever, "search", lambda *_args, **_kwargs: [chunk])

    result = evaluation.run_evaluation(
        [{
            "question": "What is the claim status?",
            "extraction_text": "Claim CLM-903 is active.",
            "evaluate_extraction": True,
        }],
        chunks=[{key: value for key, value in chunk.items() if key != "score"}],
        use_provider=True,
    )

    execution = result["metrics"]["provider_execution"]
    assert execution["opted_in"] is True
    assert execution["provider_configured"] is False
    assert execution["answer_generation_modes"] == [
        "local_extractive_provider_not_configured"
    ]
    assert execution["structured_extraction_statuses"] == ["not_configured"]
    assert execution["llm_judge_status"] == "not_configured"
    assert result["results"][0]["extraction"]["metadata"]["provider_stage_status"] == (
        "not_configured_local_heuristic_used"
    )


def test_list_based_evaluation_validates_and_runs_with_explicit_corpus(monkeypatch):
    import app.evaluation as evaluation

    chunks = [{
        "id": "list-chunk-1",
        "document_id": "list-document-1",
        "filename": "list-source.txt",
        "chunk_index": 0,
        "text": "Claim CLM-901 is active.",
    }]
    monkeypatch.setattr(
        evaluation.retriever,
        "search",
        lambda *_args, **_kwargs: [{**chunks[0], "score": 1.0}],
    )
    result = evaluation.run_evaluation(
        [{
            "question": "What is the claim status?",
            "relevant_document_ids": ["list-document-1"],
            "relevant_chunk_ids": ["list-chunk-1"],
        }],
        chunks=chunks,
        use_provider=False,
    )

    assert result["results"][0]["retrieval_relevance_level"] == "chunk"
    assert result["metrics"]["retrieval_precision_at_k"] == 0.2


@pytest.mark.parametrize(
    ("example", "message"),
    [
        (
            {
                "question": "Which source is relevant?",
                "relevant_document_ids": ["list-document-1"],
                "relevant_chunk_ids": ["list-chunk-2"],
            },
            "outside its relevant documents",
        ),
        (
            {
                "question": "Which source is relevant?",
                "relevant_chunk_ids": ["missing-list-chunk"],
            },
            "references chunk IDs",
        ),
    ],
)
def test_list_based_evaluation_rejects_invalid_references_before_generation(
    monkeypatch, example, message
):
    import app.evaluation as evaluation

    chunks = [
        {
            "id": "list-chunk-1",
            "document_id": "list-document-1",
            "text": "Claim CLM-901 is active.",
        },
        {
            "id": "list-chunk-2",
            "document_id": "list-document-2",
            "text": "Claim CLM-902 is closed.",
        },
    ]
    provider_calls = []
    monkeypatch.setattr(
        evaluation,
        "generate_answer",
        lambda *_args, **_kwargs: provider_calls.append(True),
    )

    with pytest.raises(ValueError, match=message):
        evaluation.run_evaluation([example], chunks=chunks)

    assert provider_calls == []


def test_list_based_evaluation_enforces_aggregate_size_before_generation(
    monkeypatch
):
    import app.evaluation as evaluation
    import app.models as models

    monkeypatch.setattr(models, "MAX_GOLDEN_DATASET_BYTES", 100)
    provider_calls = []
    monkeypatch.setattr(
        evaluation,
        "generate_answer",
        lambda *_args, **_kwargs: provider_calls.append(True),
    )

    with pytest.raises(ValueError, match="maximum serialized size"):
        evaluation.run_evaluation(
            [{"question": "Which source is relevant?"}],
            chunks=[{
                "id": "large-list-chunk",
                "document_id": "large-list-document",
                "text": "x" * 200,
            }],
        )

    assert provider_calls == []


def test_list_based_evaluation_rejects_references_without_a_corpus(monkeypatch):
    import app.evaluation as evaluation

    provider_calls = []
    monkeypatch.setattr(
        evaluation,
        "generate_answer",
        lambda *_args, **_kwargs: provider_calls.append(True),
    )

    with pytest.raises(ValueError, match="references document IDs"):
        evaluation.run_evaluation([{
            "question": "Which document is relevant?",
            "relevant_document_ids": ["missing-list-document"],
        }])

    assert provider_calls == []


def test_evaluation_known_outcomes_separate_matching_retrieval_and_semantics(monkeypatch):
    import app.evaluation as evaluation

    dataset = json.loads((Path(__file__).parent / "fixtures" / "evaluation_known_outcomes.json").read_text())
    chunks = [{
        "id": "chunk-doc-812",
        "document_id": "doc-812",
        "filename": "claims.txt",
        "chunk_index": 0,
        "text": "Claim CLM-812",
    }]
    monkeypatch.setattr(evaluation.retriever, "search", lambda *_args, **_kwargs: chunks)
    monkeypatch.setattr(evaluation, "generate_answer", lambda *_args, **_kwargs: ("Claim CLM-812", "fixture"))

    result = evaluation.run_evaluation(dataset, chunks=chunks, use_provider=True)
    metrics = result["metrics"]
    assert metrics["keyword_precision"] == 1
    assert metrics["keyword_recall"] == 1
    assert metrics["keyword_f1"] == 1
    assert metrics["exact_match"] == 1
    assert metrics["retrieval_precision_at_5"] == 0.2
    assert metrics["retrieval_recall_at_k"] == 1
    assert metrics["metric_categories"]["semantic_similarity"]["status"] == "not_configured"


@pytest.mark.parametrize(
    ("expected", "predicted", "scores"),
    [
        ([], [], (1.0, 1.0, 1.0)),
        (["expected"], [], (0.0, 0.0, 0.0)),
        ([], ["unexpected"], (0.0, 1.0, 0.0)),
        (["a"], ["a", "b"], (0.5, 1.0, 2 / 3)),
        (["a", "a"], ["a"], (1.0, 1.0, 1.0)),
    ],
)
def test_prf_empty_and_duplicate_label_edge_cases(expected, predicted, scores):
    actual = prf(expected, predicted)
    assert actual == pytest.approx(scores)


def test_retrieval_metrics_do_not_count_duplicate_chunk_ids_twice():
    from app.evaluation import _ranked_relevance

    precision, recall, reciprocal_rank, level = _ranked_relevance(
        {"relevant_chunk_ids": ["chunk-a", "chunk-b"]},
        [
            {"id": "chunk-a"},
            {"id": "chunk-a"},
            {"id": "chunk-a"},
            {"id": "chunk-b"},
        ],
        4,
    )
    assert precision == 0.5
    assert recall == 1
    assert reciprocal_rank == 1
    assert level == "chunk"


def test_exact_match_normalizes_punctuation_and_excludes_empty_labels(monkeypatch):
    import app.evaluation as evaluation

    monkeypatch.setattr(evaluation.retriever, "search", lambda *_args, **_kwargs: [])
    answers = iter([("policy, CLM-1!", "fixture"), ("", "fixture")])
    monkeypatch.setattr(evaluation, "generate_answer", lambda *_args, **_kwargs: next(answers))
    result = evaluation.run_evaluation([
        {"question": "What is the policy?", "expected_answer": "Policy CLM-1"},
        {"question": "What is missing?", "expected_answer": ""},
    ], use_provider=True)
    assert result["results"][0]["exact_match"] == 1
    assert result["results"][1]["exact_match"] is None
    assert result["metrics"]["exact_match"] == 1


def test_semantic_similarity_reports_missing_generated_answer(monkeypatch):
    import app.evaluation as evaluation

    class EmbeddingModel:
        def encode(self, _texts):
            return [[1.0, 0.0], [1.0, 0.0]]

    monkeypatch.setattr(evaluation.retriever, "model", EmbeddingModel())
    monkeypatch.setattr(evaluation.retriever, "search", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(evaluation, "generate_answer", lambda *_args, **_kwargs: ("", "fixture"))
    monkeypatch.setattr(
        evaluation,
        "judge_answer",
        lambda *_args, **_kwargs: {"method": "not_configured", "faithfulness_score": None, "relevance_score": None},
    )
    result = evaluation.run_evaluation(
        [{"question": "What is the policy?", "expected_answer": "Policy CLM-1"}],
        use_provider=True,
    )
    assert result["metrics"]["semantic_similarity"] is None
    assert result["metrics"]["metric_categories"]["semantic_similarity"]["status"] == "no_generated_answers"


def test_extraction_fallback_without_ground_truth_is_not_labeled(monkeypatch):
    import app.evaluation as evaluation

    monkeypatch.setattr(type(evaluation.provider), "configured", property(lambda _self: True))
    monkeypatch.setattr(evaluation.retriever, "search", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(evaluation, "generate_answer", lambda *_args, **_kwargs: ("answer", "fixture"))
    monkeypatch.setattr(
        evaluation,
        "generate_structured_extract",
        lambda *_args, **_kwargs: {
            "entities": [],
            "relationships": [],
            "metadata": {"extraction_mode": "heuristic_provider_error"},
        },
    )
    monkeypatch.setattr(
        evaluation,
        "judge_answer",
        lambda *_args, **_kwargs: {"method": "not_configured", "faithfulness_score": None, "relevance_score": None},
    )
    result = evaluation.run_evaluation([{
        "question": "What is in this document?",
        "extraction_text": "No recognized facts.",
        "evaluate_extraction": True,
    }], use_provider=True)
    assert result["metrics"]["extraction_entity_precision"] is None
    assert result["metrics"]["extraction_entity_recall"] is None
    assert result["metrics"]["extraction_entity_f1"] is None
    assert result["metrics"]["relationship_precision"] is None
    assert result["metrics"]["relationship_recall"] is None
    assert result["metrics"]["relationship_f1"] is None
    assert result["metrics"]["metric_categories"]["extraction"]["status"] == "not_labeled"


@pytest.mark.parametrize(
    ("expected_entities", "expected_relationships", "predicted_entities", "predicted_relationships", "expected_metrics"),
    [
        (
            [{"name": "CLM-1", "type": "CLAIM"}],
            [],
            [],
            [],
            {
                "extraction_entity_precision": 0,
                "extraction_entity_recall": 0,
                "extraction_entity_f1": 0,
                "relationship_precision": None,
                "relationship_recall": None,
                "relationship_f1": None,
            },
        ),
        (
            [],
            [{"source": "CLM-1", "relation": "LINKED_TO", "target": "POL-1"}],
            [{"name": "CLM-1", "type": "CLAIM"}],
            [{"source": "CLM-1", "relation": "LINKED_TO", "target": "POL-1"}],
            {
                "extraction_entity_precision": None,
                "extraction_entity_recall": None,
                "extraction_entity_f1": None,
                "relationship_precision": 1,
                "relationship_recall": 1,
                "relationship_f1": 1,
            },
        ),
        (
            [],
            [{"source": "CLM-1", "relation": "LINKED_TO", "target": "POL-1"}],
            [],
            [],
            {
                "extraction_entity_precision": None,
                "extraction_entity_recall": None,
                "extraction_entity_f1": None,
                "relationship_precision": 0,
                "relationship_recall": 0,
                "relationship_f1": 0,
            },
        ),
        (
            [{"name": "CLM-1", "type": "CLAIM"}],
            [{"source": "CLM-1", "relation": "LINKED_TO", "target": "POL-1"}],
            [{"name": "CLM-1", "type": "CLAIM"}],
            [{"source": "CLM-1", "relation": "LINKED_TO", "target": "POL-1"}],
            {
                "extraction_entity_precision": 1,
                "extraction_entity_recall": 1,
                "extraction_entity_f1": 1,
                "relationship_precision": 1,
                "relationship_recall": 1,
                "relationship_f1": 1,
            },
        ),
        (
            [
                {"name": "CLM-1", "type": "CLAIM"},
                {"name": "POL-1", "type": "POLICY"},
            ],
            [
                {"source": "CLM-1", "relation": "LINKED_TO", "target": "POL-1"},
                {"source": "CLM-1", "relation": "LINKED_TO", "target": "POL-2"},
            ],
            [
                {"name": "CLM-1", "type": "CLAIM"},
                {"name": "OTHER", "type": "OTHER"},
            ],
            [
                {"source": "CLM-1", "relation": "LINKED_TO", "target": "POL-1"},
                {"source": "CLM-1", "relation": "LINKED_TO", "target": "OTHER"},
            ],
            {
                "extraction_entity_precision": 0.5,
                "extraction_entity_recall": 0.5,
                "extraction_entity_f1": 0.5,
                "relationship_precision": 0.5,
                "relationship_recall": 0.5,
                "relationship_f1": 0.5,
            },
        ),
    ],
)
def test_extraction_metrics_require_applicable_ground_truth(
    monkeypatch,
    expected_entities,
    expected_relationships,
    predicted_entities,
    predicted_relationships,
    expected_metrics,
):
    import app.evaluation as evaluation

    monkeypatch.setattr(evaluation.retriever, "search", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        evaluation,
        "generate_structured_extract",
        lambda *_args, **_kwargs: {
            "entities": predicted_entities,
            "relationships": predicted_relationships,
            "metadata": {"extraction_mode": "heuristic"},
        },
    )

    result = evaluation.run_evaluation([{
        "question": "What is in this document?",
        "expected_extracted_entities": expected_entities,
        "expected_relationships": expected_relationships,
        "extraction_text": "Source text.",
        "evaluate_extraction": True,
    }])

    for metric, value in expected_metrics.items():
        assert result["metrics"][metric] == value


def test_extraction_aggregation_excludes_unlabeled_examples(monkeypatch):
    import app.evaluation as evaluation

    monkeypatch.setattr(evaluation.retriever, "search", lambda *_args, **_kwargs: [])
    predictions = iter([
        {
            "entities": [{"name": "UNLABELED", "type": "OTHER"}],
            "relationships": [{
                "source": "UNLABELED",
                "relation": "LINKED_TO",
                "target": "OTHER",
            }],
            "metadata": {"extraction_mode": "heuristic"},
        },
        {
            "entities": [{"name": "CLM-1", "type": "CLAIM"}],
            "relationships": [{
                "source": "CLM-1",
                "relation": "LINKED_TO",
                "target": "POL-1",
            }],
            "metadata": {"extraction_mode": "heuristic"},
        },
    ])
    monkeypatch.setattr(
        evaluation,
        "generate_structured_extract",
        lambda *_args, **_kwargs: next(predictions),
    )

    result = evaluation.run_evaluation([
        {
            "question": "What is in the unlabeled source?",
            "extraction_text": "Unlabeled source.",
            "evaluate_extraction": True,
        },
        {
            "question": "What is in the labeled source?",
            "expected_extracted_entities": [{"name": "CLM-1", "type": "CLAIM"}],
            "expected_relationships": [{
                "source": "CLM-1",
                "relation": "LINKED_TO",
                "target": "POL-1",
            }],
            "extraction_text": "Labeled source.",
            "evaluate_extraction": True,
        },
    ])

    assert result["metrics"]["extraction_entity_precision"] == 1
    assert result["metrics"]["extraction_entity_recall"] == 1
    assert result["metrics"]["extraction_entity_f1"] == 1
    assert result["metrics"]["relationship_precision"] == 1
    assert result["metrics"]["relationship_recall"] == 1
    assert result["metrics"]["relationship_f1"] == 1
    assert result["metrics"]["metric_categories"]["extraction"]["status"] == "partially_calculated"


@pytest.mark.parametrize(
    ("examples", "predictions", "expected_status"),
    [
        (
            [
                {
                    "question": "What is in source A?",
                    "evaluate_extraction": True,
                },
                {
                    "question": "What is in source B?",
                    "evaluate_extraction": True,
                },
            ],
            [],
            "no_source_context",
        ),
        (
            [
                {
                    "question": "What is in source A?",
                    "evaluate_extraction": True,
                },
                {
                    "question": "What is in source B?",
                    "extraction_text": "Source B.",
                    "evaluate_extraction": True,
                },
            ],
            [{
                "entities": [],
                "relationships": [],
                "metadata": {"extraction_mode": "heuristic"},
            }],
            "partially_calculated",
        ),
        (
            [
                {
                    "question": "What is in source A?",
                    "evaluate_extraction": True,
                },
                {
                    "question": "What is in source B?",
                    "expected_extracted_entities": [{"name": "CLM-1", "type": "CLAIM"}],
                    "extraction_text": "Source B.",
                    "evaluate_extraction": True,
                },
            ],
            [{
                "entities": [{"name": "CLM-1", "type": "CLAIM"}],
                "relationships": [],
                "metadata": {"extraction_mode": "heuristic"},
            }],
            "partially_calculated",
        ),
        (
            [
                {
                    "question": "What is in source A?",
                    "extraction_text": "Source A.",
                    "evaluate_extraction": True,
                },
                {
                    "question": "What is in source B?",
                    "expected_extracted_entities": [{"name": "CLM-1", "type": "CLAIM"}],
                    "extraction_text": "Source B.",
                    "evaluate_extraction": True,
                },
            ],
            [
                {
                    "entities": [],
                    "relationships": [],
                    "metadata": {"extraction_mode": "heuristic"},
                },
                {
                    "entities": [{"name": "CLM-1", "type": "CLAIM"}],
                    "relationships": [],
                    "metadata": {"extraction_mode": "heuristic"},
                },
            ],
            "partially_calculated",
        ),
    ],
)
def test_extraction_status_classification(
    monkeypatch,
    examples,
    predictions,
    expected_status,
):
    import app.evaluation as evaluation

    monkeypatch.setattr(evaluation.retriever, "search", lambda *_args, **_kwargs: [])
    prediction_iter = iter(predictions)
    monkeypatch.setattr(
        evaluation,
        "generate_structured_extract",
        lambda *_args, **_kwargs: next(prediction_iter),
    )

    result = evaluation.run_evaluation(examples)

    assert result["metrics"]["metric_categories"]["extraction"]["status"] == expected_status


def test_extraction_status_is_not_requested_when_extraction_is_not_requested(monkeypatch):
    import app.evaluation as evaluation

    monkeypatch.setattr(evaluation.retriever, "search", lambda *_args, **_kwargs: [])

    result = evaluation.run_evaluation([{
        "question": "What is in this document?",
    }])

    assert result["metrics"]["metric_categories"]["extraction"]["status"] == "not_requested"


def test_evaluation_counts_gemini_structured_extraction(monkeypatch):
    import app.evaluation as evaluation

    monkeypatch.setattr(type(evaluation.provider), "configured", property(lambda _self: True))
    monkeypatch.setattr(evaluation.retriever, "search", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(evaluation, "generate_answer", lambda *_args, **_kwargs: ("answer", "fixture"))
    monkeypatch.setattr(
        evaluation,
        "generate_structured_extract",
        lambda *_args, **_kwargs: {
            "entities": [],
            "relationships": [],
            "metadata": {"extraction_mode": "gemini_structured"},
        },
    )
    monkeypatch.setattr(
        evaluation,
        "judge_answer",
        lambda *_args, **_kwargs: {"method": "not_configured", "faithfulness_score": None, "relevance_score": None},
    )

    result = evaluation.run_evaluation([{
        "question": "What is in this document?",
        "expected_extracted_entities": [{"name": "CLM-1", "type": "CLAIM"}],
        "expected_relationships": [{
            "source": "CLM-1",
            "relation": "LINKED_TO",
            "target": "POL-1",
        }],
        "extraction_text": "No recognized facts.",
        "evaluate_extraction": True,
    }], use_provider=True)

    assert result["metrics"]["metric_categories"]["extraction"]["status"] == "calculated"


def test_duplicate_processing_job_submission_is_deduplicated(api_client, monkeypatch):
    _client, session_factory, _engine, _main, _auth, _providers = api_client
    from app import tasks
    from app.celery_app import celery_app
    from app.processing_jobs import create_processing_job, dispatch_job

    class BrokerConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def ensure_connection(self, max_retries):
            assert max_retries == 0

        def Producer(self):
            return self

    published = []
    monkeypatch.setattr(celery_app, "connection_for_write", BrokerConnection)
    monkeypatch.setattr(tasks.process_document_task, "apply_async", lambda **kwargs: published.append(kwargs))
    with session_factory() as db:
        document = Document(id="outbox-document", filename="outbox.txt", status="PENDING")
        db.add(document)
        job = create_processing_job(db, document)
        db.commit()
        job_id = job.id

    assert dispatch_job(job_id) is True
    assert dispatch_job(job_id) is False
    assert len(published) == 1
    assert published[0]["args"] == [job_id]
    assert published[0]["task_id"] == job_id
    with session_factory() as db:
        job = db.get(ProcessingJob, job_id)
        assert job.status == "QUEUED"
        assert job.attempts == 0
        assert job.dispatched_at is not None


def test_stale_job_is_requeued_and_effects_remain_idempotent(api_client, tmp_path, monkeypatch):
    _client, session_factory, _engine, _main, _auth, _providers = api_client
    from app import storage, tasks
    from app.celery_app import celery_app
    from app.processing_jobs import create_processing_job, execute_processing_job, recover_processing_jobs

    class BrokerConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def ensure_connection(self, max_retries):
            assert max_retries == 0

        def Producer(self):
            return self

    source = Path(storage.DATA_DIR) / "recover.txt"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("Claim CLM-881 is assigned to Northwind Ltd.", encoding="utf-8")
    monkeypatch.setattr(celery_app, "connection_for_write", BrokerConnection)
    monkeypatch.setattr(tasks.process_document_task, "apply_async", lambda **_kwargs: None)
    with session_factory() as db:
        document = Document(
            id="recover-document",
            filename=source.name,
            source_path=str(source),
            status="PROCESSING",
        )
        db.add(document)
        job = create_processing_job(db, document)
        job.status = "PROCESSING"
        job.attempts = 1
        job.lease_owner = "terminated-worker"
        job.lease_expires_at = utc_now() - timedelta(minutes=2)
        document.status = "PROCESSING"
        db.commit()
        job_id = job.id

    recovery = recover_processing_jobs()
    assert recovery["recovered"] == 1
    assert execute_processing_job(job_id)["status"] == "COMPLETED"
    assert execute_processing_job(job_id)["status"] == "COMPLETED"
    with session_factory() as db:
        document = db.get(Document, "recover-document")
        job = db.get(ProcessingJob, job_id)
        assert document.status == "COMPLETED"
        assert job.status == "COMPLETED"
        assert job.attempts == 2
        chunk_count = db.scalar(
            select(func.count()).select_from(DocumentChunk).where(DocumentChunk.document_id == document.id)
        )
        edge_count = db.scalar(
            select(func.count()).select_from(GraphEdge).where(GraphEdge.document_id == document.id)
        )
        assert chunk_count == document.chunk_count
        assert edge_count == 3


def test_concurrent_workers_cannot_claim_one_job_twice(api_client, tmp_path):
    _client, session_factory, _engine, _main, _auth, _providers = api_client
    from app import storage
    from app.processing_jobs import create_processing_job, execute_processing_job

    source = Path(storage.DATA_DIR) / "concurrent-job.txt"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("Claim CLM-990 is assigned to Northwind Ltd.", encoding="utf-8")
    with session_factory() as db:
        document = Document(
            id="concurrent-job-document",
            filename=source.name,
            source_path=str(source),
            status="PENDING",
        )
        db.add(document)
        job = create_processing_job(db, document)
        db.commit()
        job_id = job.id

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(execute_processing_job, [job_id, job_id]))
    assert all(result["status"] in {"PROCESSING", "COMPLETED"} for result in results)
    with session_factory() as db:
        job = db.get(ProcessingJob, job_id)
        assert job.status == "COMPLETED"
        assert job.attempts == 1


def test_active_processing_jobs_are_unique_per_document(api_client):
    _client, session_factory, _engine, _main, _auth, _providers = api_client
    from app.processing_jobs import create_processing_job

    with session_factory() as db:
        document = Document(id="single-active-job", filename="single.txt", status="PENDING")
        db.add(document)
        first = create_processing_job(db, document)
        db.commit()
        first_id = first.id

    with session_factory() as db:
        duplicate = ProcessingJob(
            id="different-job-same-document",
            document_id="single-active-job",
            status="QUEUED",
        )
        db.add(duplicate)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

    with session_factory() as db:
        assert db.get(ProcessingJob, first_id).status == "PENDING"
        assert db.get(ProcessingJob, "different-job-same-document") is None


def test_active_job_unique_index_compiles_for_postgres_and_sqlite():
    from sqlalchemy.dialects import postgresql, sqlite
    from sqlalchemy.schema import CreateIndex

    index = next(
        index
        for index in ProcessingJob.__table__.indexes
        if index.name == "uq_processing_jobs_one_active_per_document"
    )
    for dialect in (postgresql.dialect(), sqlite.dialect()):
        statement = str(CreateIndex(index).compile(dialect=dialect))
        assert "CREATE UNIQUE INDEX" in statement
        assert "WHERE status IN ('PENDING', 'QUEUED', 'PROCESSING')" in statement


def test_postgres_worker_lock_uses_document_id_for_different_jobs(api_client, monkeypatch):
    _client, session_factory, _engine, _main, _auth, _providers = api_client
    from app import database
    import app.processing_jobs as processing_jobs

    with session_factory() as db:
        document = Document(id="document-lock-scope", filename="lock.txt", status="PENDING")
        db.add(document)
        first = processing_jobs.create_processing_job(db, document)
        db.commit()
        first_id = first.id
        first.status = "COMPLETED"
        second = ProcessingJob(
            id="second-job-for-document",
            document_id=document.id,
            status="COMPLETED",
        )
        db.add(second)
        db.commit()

    keys = []

    class LockConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def scalar(self, _statement):
            return True

        def commit(self):
            return None

    fake_engine = SimpleNamespace(
        dialect=SimpleNamespace(name="postgresql"),
        connect=lambda: LockConnection(),
    )
    monkeypatch.setattr(database, "engine", fake_engine)
    monkeypatch.setattr(
        processing_jobs,
        "_document_advisory_lock_key",
        lambda document_id: keys.append(document_id) or 123,
    )
    monkeypatch.setattr(
        processing_jobs,
        "_execute_with_lease",
        lambda job_id, password: {"job_id": job_id, "status": "COMPLETED"},
    )

    assert processing_jobs.execute_processing_job(first_id)["status"] == "COMPLETED"
    assert processing_jobs.execute_processing_job("second-job-for-document")["status"] == "COMPLETED"
    assert keys == ["document-lock-scope", "document-lock-scope"]


def test_simultaneous_retry_requests_create_one_active_job(api_client, monkeypatch):
    client, session_factory, _engine, main, _auth, _providers = api_client
    from threading import Barrier

    barrier = Barrier(2)
    monkeypatch.setattr(main, "CELERY_ENABLED", True)

    def wait_for_both_retries(_path):
        barrier.wait(timeout=10)
        return True

    monkeypatch.setattr(main, "source_exists", wait_for_both_retries)
    dispatched = []
    monkeypatch.setattr(main, "dispatch_job", lambda job_id: dispatched.append(job_id) or True)
    with session_factory() as db:
        document = Document(
            id="retry-race-document",
            filename="retry.txt",
            source_path="local-test-source",
            status="FAILED",
        )
        db.add(document)
        db.commit()

    def retry():
        return client.post("/api/documents/retry-race-document/retry")

    with ThreadPoolExecutor(max_workers=2) as executor:
        responses = list(executor.map(lambda _index: retry(), range(2)))

    assert sorted(response.status_code for response in responses) == [200, 409]
    with session_factory() as db:
        document = db.get(Document, "retry-race-document")
        active_jobs = db.scalars(
            select(ProcessingJob).where(
                ProcessingJob.document_id == document.id,
                ProcessingJob.status.in_(("PENDING", "QUEUED", "PROCESSING")),
            )
        ).all()
        assert document.status == "QUEUED"
        assert len(active_jobs) == 1
        assert document.task_id == active_jobs[0].id
    assert len(dispatched) == 1


def test_transient_job_failures_preserve_error_and_stop_at_retry_limit(api_client, tmp_path, monkeypatch):
    _client, session_factory, _engine, _main, _auth, _providers = api_client
    from app import storage
    import app.processing_jobs as processing_jobs

    source = Path(storage.DATA_DIR) / "retry-job.txt"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("Claim CLM-401 is active.", encoding="utf-8")
    with session_factory() as db:
        document = Document(
            id="retry-job-document",
            filename=source.name,
            source_path=str(source),
            status="PENDING",
        )
        db.add(document)
        job = processing_jobs.create_processing_job(db, document)
        db.commit()
        job_id = job.id

    def database_failure(*_args, **_kwargs):
        raise OperationalError("process document", {}, RuntimeError("database unavailable"))

    monkeypatch.setattr(processing_jobs, "process_document", database_failure)
    for expected_attempt in range(1, 4):
        result = processing_jobs.execute_processing_job(job_id)
        with session_factory() as db:
            job = db.get(ProcessingJob, job_id)
            assert job.attempts == expected_attempt
            assert job.last_error["error_type"] == "OperationalError"
            assert result["status"] == ("QUEUED" if expected_attempt < 3 else "FAILED")
            if expected_attempt < 3:
                job.next_attempt_at = utc_now() - timedelta(seconds=1)
                db.commit()
    with session_factory() as db:
        job = db.get(ProcessingJob, job_id)
        assert job.status == "FAILED"
        assert job.attempts == job.max_attempts == 3
