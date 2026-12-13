import os
import re

import pytest

from app.llm import generate_answer, generate_general_answer, generate_structured_extract
from app.providers import GeminiProvider


pytestmark = pytest.mark.live_provider


@pytest.fixture(scope="module")
def live_gemini():
    if os.getenv("INSUREGRAPH_RUN_LIVE_GEMINI_TESTS", "").lower() != "true":
        pytest.skip("Live Gemini integration is opt-in; status: NOT VERIFIED.")
    provider = GeminiProvider()
    if not provider.configured:
        pytest.skip("GEMINI_API_KEY is not configured; live integration status: NOT VERIFIED.")
    validation = provider.validate_credentials()
    if not validation.get("valid"):
        pytest.fail(f"Gemini credential validation failed: {validation.get('status')}.")
    return provider


def test_live_gemini_rag_answer_is_citation_validated(live_gemini, monkeypatch):
    import app.llm as llm_module

    monkeypatch.setattr(llm_module, "provider", live_gemini)
    answer, mode = generate_answer(
        "What is the policy limit?",
        [{
            "filename": "policy.txt",
            "chunk_index": 0,
            "text": "The policy limit is exactly 75,000 USD.",
            "score": 1.0,
        }],
    )

    assert mode == "gemini_cited_answer"
    assert "[S1]" in answer
    assert live_gemini.usage_totals["total_tokens"] > 0


def test_live_gemini_general_answer_has_no_document_citations(live_gemini, monkeypatch):
    import app.llm as llm_module

    monkeypatch.setattr(llm_module, "provider", live_gemini)
    answer, mode = generate_general_answer("Why do people use insurance?")

    assert mode == "general_ai"
    assert answer.strip()
    assert not re.search(r"\[S\d+\]", answer)
    assert live_gemini.usage_totals["total_tokens"] > 0


def test_live_gemini_answers_the_reported_document_question_with_synthetic_evidence(live_gemini, monkeypatch):
    import app.llm as llm_module

    monkeypatch.setattr(llm_module, "provider", live_gemini)
    answer, mode = generate_answer(
        (
            "According to Gen AI Notes.pdf, explain Retrieval-Augmented Generation (RAG). "
            "Include the key steps and an example mentioned in the document."
        ),
        [{
            "id": "live-rag-chunk-16",
            "document_id": "live-rag-document",
            "filename": "Gen AI Notes.pdf",
            "chunk_index": 16,
            "text": (
                "Retrieval-Augmented Generation (RAG) combines retrieval with text generation. "
                "The key steps are indexing a knowledge source, retrieving relevant passages, "
                "adding them to the prompt, and generating an answer grounded in the evidence. "
                "For example, retrieve a policy passage before answering a coverage question."
            ),
            "score": 1.0,
        }],
        require_provider=True,
    )

    assert mode == "gemini_cited_answer"
    assert "[S1]" in answer
    assert live_gemini.usage_totals["total_tokens"] > 0


def test_live_gemini_structured_extraction_has_source_evidence(live_gemini, monkeypatch):
    import app.llm as llm_module

    monkeypatch.setattr(llm_module, "provider", live_gemini)
    result = generate_structured_extract(
        "Claim CLM-4812 belongs to Northwind Ltd. The approved amount is 75000 USD.",
        "live-integration.txt",
        document_id="live-document",
    )

    assert result["metadata"]["extraction_mode"] == "gemini_structured"
    assert any(entity["name"] == "CLM-4812" for entity in result["entities"])
    assert all(entity["evidence"]["source_document_id"] == "live-document" for entity in result["entities"])
    assert live_gemini.usage_totals["total_tokens"] > 0
