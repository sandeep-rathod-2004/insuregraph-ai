import os

import pytest

from app.llm import generate_answer, generate_structured_extract, judge_answer
from app.providers import ProviderError, provider


@pytest.fixture(scope="module")
def live_openai():
    if os.getenv("INSUREGRAPH_RUN_LIVE_LLM_TESTS", "").lower() != "true":
        pytest.skip("Live OpenAI integration is opt-in; status: NOT VERIFIED.")
    if not provider.configured:
        pytest.skip("OPENAI_API_KEY is not configured; live integration status: NOT VERIFIED.")
    credentials = provider.validate_credentials()
    if not credentials.get("valid"):
        pytest.skip("Configured OpenAI credentials were not validated; live integration status: NOT VERIFIED.")
    return provider


def test_live_structured_document_extraction(live_openai):
    result = generate_structured_extract(
        "Claim CLM-4812 belongs to Northwind Ltd. The approved amount is 75000 USD.",
        "live-integration.txt",
    )
    assert result["metadata"]["extraction_mode"] == "openai_structured"
    assert any(entity["name"] == "CLM-4812" for entity in result["entities"])


def test_live_rag_generation_and_source_citation(live_openai):
    answer, mode = generate_answer(
        "What is the policy limit?",
        [{
            "filename": "policy.txt",
            "chunk_index": 0,
            "text": "The policy limit is exactly 75,000 USD.",
            "score": 1.0,
        }],
    )
    assert mode == "openai_verbatim_evidence"
    assert "[S1]" in answer
    assert "75,000" in answer or "75000" in answer


def test_live_insufficient_context_does_not_call_for_an_answer(live_openai):
    answer, mode = generate_answer("What is the policy limit?", [])
    assert mode == "insufficient_context"
    assert "could not find supporting information" in answer


def test_live_provider_failure_is_reported_without_secret_leakage(live_openai, monkeypatch):
    import app.providers as provider_module

    monkeypatch.setattr(provider_module, "OPENAI_MODEL", "insuregraph-model-not-found-for-integration-test")
    with pytest.raises(ProviderError) as error:
        provider.answer("Summarize this evidence.", "Evidence: integration test.")
    assert error.value.code in {"provider_request_failed", "provider_unavailable"}
    configured_secret = provider_module.OPENAI_API_KEY
    assert not configured_secret or configured_secret not in str(error.value)


def test_live_llm_judge_is_advisory_and_schema_validated(live_openai):
    result = judge_answer(
        "What is the policy limit?",
        "The policy limit is 75,000 USD. [S1]",
        "[S1] The policy limit is exactly 75,000 USD.",
    )
    assert result["method"] == "llm_judge_advisory"
    assert 1 <= result["score"] <= 5
    assert result["reason"]


def test_live_z_provider_tracks_usage_without_recording_prompts(live_openai):
    usage = live_openai.usage_totals
    assert usage["requests"] > 0
    assert usage["total_tokens"] > 0
    assert set(usage) == {"requests", "prompt_tokens", "completion_tokens", "total_tokens"}
