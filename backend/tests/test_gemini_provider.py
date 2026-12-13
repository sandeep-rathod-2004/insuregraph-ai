import json
from types import SimpleNamespace

import pytest
from google.genai.errors import APIError
from pydantic import BaseModel

from app.providers import (
    GeminiProvider,
    ProviderError,
    StructuredOutputError,
    create_provider,
)


class PolicyNumber(BaseModel):
    policy_number: str


def _fake_provider(monkeypatch, response_or_error):
    import app.providers as provider_module

    calls = []

    class FakeModels:
        def get(self, **kwargs):
            calls.append({"operation": "get", **kwargs})
            return SimpleNamespace(
                name=f"models/{kwargs['model']}",
                supported_actions=["generateContent"],
            )

        def generate_content(self, **kwargs):
            calls.append(kwargs)
            if callable(response_or_error):
                return response_or_error(kwargs, len(calls))
            if isinstance(response_or_error, list):
                result = response_or_error[len(calls) - 1]
                if isinstance(result, Exception):
                    raise result
                return result
            return response_or_error

    class FakeClient:
        models = FakeModels()

    monkeypatch.setattr(provider_module, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(provider_module, "GEMINI_MODEL", "gemini-test-model")
    return GeminiProvider(client=FakeClient()), calls


def _response(text, prompt_tokens=4, output_tokens=3):
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            total_token_count=prompt_tokens + output_tokens,
        ),
    )


def _repair_response(*replacements):
    return _response(json.dumps({
        "blocks": [
            {"block_id": block_id, "text": text}
            for block_id, text in replacements
        ],
    }))


def test_provider_selection_and_unsupported_name(monkeypatch):
    import app.providers as provider_module
    from app.config import _ai_provider

    assert create_provider("gemini").name == "gemini"
    assert create_provider("OPENAI").name == "openai"
    monkeypatch.setattr(provider_module, "AI_PROVIDER", "gemini")
    assert create_provider().name == "gemini"
    with pytest.raises(ValueError, match="AI_PROVIDER"):
        _ai_provider("anthropic")
    with pytest.raises(ValueError, match="Unsupported AI provider"):
        create_provider("unsupported")


def test_gemini_status_reports_missing_key_without_request(monkeypatch):
    import app.providers as provider_module

    monkeypatch.setattr(provider_module, "GEMINI_API_KEY", "")
    result = GeminiProvider().status()
    assert result["provider"] == "gemini"
    assert result["configured"] is False
    assert result["status"] == "missing_api_key"


def test_gemini_client_uses_key_timeout_and_bounded_sdk_retries(monkeypatch):
    import app.providers as provider_module

    client_options = []
    requests = []

    class FakeModels:
        def generate_content(self, **kwargs):
            requests.append(kwargs)
            return _response("Generated.")

    class FakeClient:
        models = FakeModels()

    def create_client(**kwargs):
        client_options.append(kwargs)
        return FakeClient()

    monkeypatch.setattr(provider_module, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(provider_module, "GEMINI_TIMEOUT_SECONDS", 5.5)
    monkeypatch.setattr(provider_module.genai, "Client", create_client)
    provider = GeminiProvider()

    assert provider.answer("Question?", "[S1] Evidence.") == "Generated."
    assert client_options[0]["api_key"] == "test-gemini-key"
    assert client_options[0]["http_options"].timeout == 5500
    assert client_options[0]["http_options"].retry_options.attempts == 1
    assert requests[0]["model"] == provider_module.GEMINI_MODEL


def test_gemini_credential_validation_reports_valid_model(monkeypatch):
    provider, calls = _fake_provider(monkeypatch, _response("OK"))

    result = provider.validate_credentials()

    assert result == {
        "provider": "gemini",
        "valid": True,
        "model": "gemini-test-model",
        "status": "valid",
    }
    assert calls[0]["operation"] == "get"
    assert calls[0]["model"] == "gemini-test-model"
    assert provider.usage_totals["requests"] == 0


def test_gemini_credential_validation_classifies_authentication_error(monkeypatch):
    provider, _ = _fake_provider(monkeypatch, _response("unused"))

    def reject_credentials(**kwargs):
        raise APIError(401, {"error": {"message": "API key not valid"}})

    monkeypatch.setattr(provider._client.models, "get", reject_credentials)

    result = provider.validate_credentials()

    assert result["valid"] is False
    assert result["status"] == "invalid_credentials"


def test_gemini_credential_validation_classifies_unsupported_model(monkeypatch):
    provider, _ = _fake_provider(monkeypatch, _response("unused"))
    monkeypatch.setattr(
        provider._client.models,
        "get",
        lambda **kwargs: SimpleNamespace(supported_actions=["embedContent"]),
    )

    result = provider.validate_credentials()

    assert result["valid"] is False
    assert result["status"] == "model_unsupported"


def test_gemini_text_generation_uses_selected_model_and_tracks_usage(monkeypatch):
    provider, calls = _fake_provider(monkeypatch, _response("Evidence-backed answer."))

    result = provider.answer("What is covered?", "[S1] The policy covers fire damage.")

    assert result == "Evidence-backed answer."
    assert calls[0]["model"] == "gemini-test-model"
    assert calls[0]["config"].system_instruction
    assert "Every factual paragraph" in calls[0]["contents"]
    assert "at most 6-8 concise top-level bullets" in calls[0]["contents"]
    assert "Cite each content block independently" in calls[0]["contents"]
    assert provider.usage_totals == {
        "requests": 1,
        "prompt_tokens": 4,
        "completion_tokens": 3,
        "total_tokens": 7,
    }


def test_gemini_citation_repair_requests_json_block_replacements(monkeypatch):
    repair_json = '{"blocks":[{"block_id":"B1","text":"Supported claim. [S1]"}]}'
    provider, calls = _fake_provider(monkeypatch, _response(repair_json))

    result = provider.repair_answer(
        "What does the document say?",
        "[S1] Evidence for the claim.",
        '{"blocks":[{"block_id":"B1","kind":"paragraph","text":"Uncited claim."}]}',
    )

    assert result == repair_json
    assert calls[0]["config"].response_mime_type == "application/json"
    assert "exactly one replacement for each requested block_id" in calls[0]["contents"]
    assert "<uncited_blocks>" in calls[0]["contents"]


def test_gemini_structured_generation_uses_pydantic_schema(monkeypatch):
    provider, calls = _fake_provider(monkeypatch, _response('{"policy_number":"POL-82"}'))

    result = provider.structured("Extract the policy number.", PolicyNumber)

    assert result == PolicyNumber(policy_number="POL-82")
    assert calls[0]["config"].response_mime_type == "application/json"
    assert "policy_number" in calls[0]["config"].response_schema.properties


def test_gemini_structured_schema_inlines_models_and_strips_unsupported_keywords(monkeypatch):
    from app.models import ExtractedRecord

    provider, calls = _fake_provider(
        monkeypatch,
        _response('{"summary_quote":"Claim CLM-501 is active.","entities":[],"relationships":[]}'),
    )

    result = provider.structured("Extract the claim.", ExtractedRecord)
    schema = calls[0]["config"].response_schema.model_dump(by_alias=True, exclude_none=True)

    def contains_key(value, key):
        if isinstance(value, dict):
            return key in value or any(contains_key(item, key) for item in value.values())
        if isinstance(value, list):
            return any(contains_key(item, key) for item in value)
        return False

    assert result.summary_quote == "Claim CLM-501 is active."
    assert not contains_key(schema, "additionalProperties")
    assert not contains_key(schema, "$ref")
    assert not contains_key(schema, "maxItems")
    assert not contains_key(schema, "maxLength")


@pytest.mark.parametrize("outputs", [
    ["not-json", "still-not-json"],
    ['{"missing":"required field"}', '{"missing":"required field"}'],
])
def test_gemini_invalid_json_and_schema_output_get_one_correction(monkeypatch, outputs):
    provider, calls = _fake_provider(
        monkeypatch,
        [_response(output) for output in outputs],
    )

    with pytest.raises(StructuredOutputError):
        provider.structured("Extract the policy number.", PolicyNumber)

    assert len(calls) == 2
    assert "previous response was invalid" in calls[1]["contents"]


def test_gemini_structured_output_recovers_after_one_correction(monkeypatch):
    provider, calls = _fake_provider(
        monkeypatch,
        [_response("not-json"), _response('{"policy_number":"POL-82"}')],
    )

    assert provider.structured("Extract the policy number.", PolicyNumber) == PolicyNumber(
        policy_number="POL-82"
    )
    assert len(calls) == 2


def test_gemini_empty_response_is_an_error(monkeypatch):
    provider = _fake_provider(monkeypatch, _response(""))[0]

    with pytest.raises(ProviderError) as error:
        provider.answer("Question?", "[S1] Evidence.")

    assert error.value.code == "empty_provider_response"
    assert error.value.metadata == {"response_empty": True}


def test_gemini_invalid_structured_schema_error_is_distinguishable(monkeypatch):
    provider = _fake_provider(
        monkeypatch,
        [APIError(400, {
            "error": {
                "message": "Unknown name additional_properties at generation_config.response_schema",
            },
        })],
    )[0]

    with pytest.raises(ProviderError) as error:
        provider.structured("Extract the policy number.", PolicyNumber)

    assert error.value.code == "invalid_structured_schema"


def test_gemini_authentication_error_is_classified_without_key_leak(monkeypatch):
    provider = _fake_provider(
        monkeypatch,
        [APIError(401, {"error": {"message": "API key not valid"}})],
    )[0]

    with pytest.raises(ProviderError) as error:
        provider.answer("Question?", "[S1] Evidence.")

    assert error.value.code == "invalid_credentials"
    assert "test-gemini-key" not in str(error.value)


def test_gemini_quota_exhaustion_is_not_retried(monkeypatch):
    import app.providers as provider_module

    provider, calls = _fake_provider(
        monkeypatch,
        [APIError(429, {"error": {"message": "Quota exceeded for this project"}})],
    )
    monkeypatch.setattr(provider_module, "GEMINI_MAX_RETRIES", 2)

    with pytest.raises(ProviderError) as error:
        provider.answer("Question?", "[S1] Evidence.")

    assert error.value.code == "quota_exhausted"
    assert len(calls) == 1


def test_gemini_rate_limit_is_retried(monkeypatch):
    import app.providers as provider_module

    provider, calls = _fake_provider(
        monkeypatch,
        [
            APIError(429, {"error": {"message": "Rate limit exceeded"}}),
            _response("Recovered."),
        ],
    )
    delays = []
    monkeypatch.setattr(provider_module, "GEMINI_MAX_RETRIES", 1)
    monkeypatch.setattr(provider_module.time, "sleep", delays.append)

    assert provider.answer("Question?", "[S1] Evidence.") == "Recovered."
    assert len(calls) == 2
    assert delays == [1]


def test_gemini_timeout_is_retried_and_then_reported(monkeypatch):
    import app.providers as provider_module

    provider, calls = _fake_provider(
        monkeypatch,
        [TimeoutError(), TimeoutError()],
    )
    delays = []
    monkeypatch.setattr(provider_module, "GEMINI_MAX_RETRIES", 1)
    monkeypatch.setattr(provider_module.time, "sleep", delays.append)

    with pytest.raises(ProviderError) as error:
        provider.answer("Question?", "[S1] Evidence.")

    assert error.value.code == "provider_timeout"
    assert len(calls) == 2
    assert delays == [1]


def test_gemini_unavailable_model_is_classified(monkeypatch):
    provider = _fake_provider(
        monkeypatch,
        [APIError(404, {"error": {"message": "Model not found"}})],
    )[0]

    with pytest.raises(ProviderError) as error:
        provider.answer("Question?", "[S1] Evidence.")

    assert error.value.code == "model_unavailable"


def test_gemini_rag_still_validates_citations(monkeypatch):
    import app.llm as llm_module

    provider, calls = _fake_provider(
        monkeypatch,
        _response("The retrieved record shows that claim CLM-501 is currently active. [S1]"),
    )
    monkeypatch.setattr(llm_module, "provider", provider)

    answer, mode = llm_module.generate_answer(
        "Is the claim active?",
        [{
            "filename": "claims.txt",
            "chunk_index": 0,
            "text": "Claim CLM-501 is active.",
            "score": 0.9,
        }],
    )

    assert mode == "gemini_cited_answer"
    assert answer == "The retrieved record shows that claim CLM-501 is currently active. [S1]"
    assert "synthesize related evidence" in calls[0]["config"].system_instruction
    assert "Every factual paragraph" in calls[0]["config"].system_instruction


def test_weak_irrelevant_retrieval_hit_reproduces_citation_error(monkeypatch):
    import app.llm as llm_module

    provider, calls = _fake_provider(
        monkeypatch,
        [
            _response("The retrieved policy does not state a deductible."),
            _repair_response(("B1", "The policy does not state a deductible. [S9]")),
        ],
    )
    monkeypatch.setattr(llm_module, "provider", provider)

    with pytest.raises(ProviderError) as error:
        llm_module.generate_answer(
            "What is the deductible in my policy?",
            [{
                "id": "policy-chunk",
                "document_id": "policy-1",
                "filename": "policy.pdf",
                "chunk_index": 0,
                "text": "The policy covers wind damage to the insured building.",
                "score": 0.1353,
            }],
            require_provider=True,
        )

    assert error.value.code == "ungrounded_provider_response"
    assert "Gemini response did not contain valid citations" in str(error.value)
    assert error.value.metadata["citation_ids_found"] == ["S9"]
    assert error.value.metadata["unknown_citation_ids"] == ["S9"]
    assert error.value.metadata["has_uncited_content_lines"] is True
    assert error.value.metadata["repair_attempted"] is True
    assert error.value.metadata["repair_succeeded"] is False
    assert len(calls) == 2
    assert "[S1]" in calls[0]["contents"]
    assert "[S1]" in calls[1]["contents"]


def test_gemini_multiline_markdown_answer_accepts_only_known_citations(monkeypatch):
    import app.llm as llm_module

    answer_text = (
        "## Coverage summary\n\n"
        "- Wind damage is covered. [S1]\n"
        "- Earthquake damage is excluded. [S2]\n\n"
        "| Topic | Finding |\n"
        "| --- | --- |\n"
        "| Wind | Covered. [S1] |"
    )
    assert llm_module._citation_validation(answer_text, {"S1": {}, "S2": {}})["valid"]
    provider, _calls = _fake_provider(monkeypatch, _response(answer_text))
    monkeypatch.setattr(llm_module, "provider", provider)

    answer, mode = llm_module.generate_answer(
        "What does this policy cover?",
        [
            {"filename": "policy.pdf", "chunk_index": 0, "text": "Wind damage is covered.", "score": 0.8},
            {"filename": "policy.pdf", "chunk_index": 1, "text": "Earthquake damage is excluded.", "score": 0.7},
        ],
        require_provider=True,
    )

    assert mode == "gemini_cited_answer"
    assert answer == answer_text


def test_gemini_long_summary_validates_each_cited_markdown_block():
    import app.llm as llm_module

    answer_text = (
        "# Document summary\n"
        "Overview\n"
        "--------\n"
        "RAG combines retrieval and generation across multiple sources\n"
        "to ground answers in relevant evidence. [S1]\n\n"
        "The notes describe indexing, retrieval, and evidence-based response generation. [S2]\n\n"
        "## Steps and examples\n"
        "- Index source material before answering. [S3]\n"
        "  - Retrieve passages relevant to the question\n"
        "    across multiple sections. [S5]\n"
        "    - Keep the passages linked to their source IDs. [S6]\n"
        "- Use retrieved evidence to compose the answer. [S17]\n"
        "1. Add relevant passages to the prompt. [S18]\n"
        "2) Generate a response constrained by that evidence. [S19]\n\n"
        "## Summary table\n"
        "| Topic | Finding |\n"
        "| :--- | ---: |\n"
        "| Retrieval | Relevant passages are selected. [S21] |\n"
        "| Generation | The response uses selected evidence. [S32] |\n\n"
        "---"
    )
    sources = {f"S{index}": {"text": "synthetic evidence"} for index in range(1, 34)}

    diagnostics = llm_module._citation_validation(answer_text, sources)

    assert diagnostics["source_count"] == 33
    assert diagnostics["citation_ids_found"] == [
        "S1", "S2", "S3", "S5", "S6", "S17", "S18", "S19", "S21", "S32",
    ]
    assert diagnostics["valid"] is True
    assert diagnostics["uncited_content_line_numbers"] == []


def test_gemini_long_summary_rejects_one_uncited_nested_bullet_with_line_metadata():
    import app.llm as llm_module

    answer_text = (
        "## Findings\n"
        "- Supported parent point. [S1]\n"
        "  - Supported nested point. [S2]\n"
        "    - Unsupported nested claim.\n"
        "- Another supported point. [S3]"
    )
    sources = {f"S{index}": {"text": "synthetic evidence"} for index in range(1, 34)}

    diagnostics = llm_module._citation_validation(answer_text, sources)

    assert diagnostics["valid"] is False
    assert diagnostics["uncited_content_line_count"] == 1
    assert diagnostics["uncited_content_blocks"] == [{
        "block_index": 3,
        "kind": "list_item",
        "line_numbers": [4],
        "block_line_numbers": [4],
    }]


@pytest.mark.parametrize("uncited_count", [14, 15])
def test_synthetic_33_source_summary_reports_exact_uncited_line_positions(uncited_count):
    import app.llm as llm_module

    citation_ids = [1, 2, 3, 5, 6, 17, 18, 19, 21, 32]
    answer_lines = ["# Synthetic summary"]
    answer_lines.extend(
        f"- Supported synthetic point {index}. [S{source_id}]"
        for index, source_id in enumerate(citation_ids, start=1)
    )
    answer_lines.extend(["## Additional details", ""])
    uncited_line_numbers = []
    for index in range(1, uncited_count + 1):
        answer_lines.append(f"Synthetic factual line {index}.")
        uncited_line_numbers.append(len(answer_lines))
        answer_lines.append("")
    sources = {f"S{index}": {"text": "synthetic evidence"} for index in range(1, 34)}

    diagnostics = llm_module._citation_validation("\n".join(answer_lines), sources)

    assert diagnostics["source_count"] == 33
    assert diagnostics["citation_ids_found"] == [f"S{index}" for index in citation_ids]
    assert diagnostics["uncited_content_line_count"] == uncited_count
    assert diagnostics["uncited_content_line_numbers"] == uncited_line_numbers
    assert diagnostics["valid"] is False


def test_synthetic_long_summary_reproduces_18_to_11_uncited_list_blocks():
    import app.llm as llm_module

    citation_ids = [1, 2, 3, 5, 6, 17, 18, 19, 21, 32]
    sources = {f"S{index}": {"text": "synthetic evidence"} for index in range(1, 34)}

    def summary_with_uncited_bullets(count):
        return "\n".join([
            "## Synthetic long summary",
            *[
                f"- Supported point {index}. [S{source_id}]"
                for index, source_id in enumerate(citation_ids, start=1)
            ],
            *[f"- Synthetic factual point {index}." for index in range(count)],
        ])

    initial = llm_module._citation_validation(summary_with_uncited_bullets(18), sources)
    repaired = llm_module._citation_validation(summary_with_uncited_bullets(11), sources)

    assert initial["source_count"] == repaired["source_count"] == 33
    assert initial["unknown_citation_ids"] == repaired["unknown_citation_ids"] == []
    assert initial["uncited_content_block_count"] == 18
    assert repaired["uncited_content_block_count"] == 11
    assert {block["kind"] for block in initial["uncited_content_blocks"]} == {"list_item"}
    assert {block["kind"] for block in repaired["uncited_content_blocks"]} == {"list_item"}
    assert initial["valid"] is False
    assert repaired["valid"] is False


def test_synthetic_33_source_repair_preserves_valid_blocks_and_replaces_only_seven_uncited_blocks(monkeypatch):
    import app.llm as llm_module

    source_ids = [1, 12, 21, 27, 29, 32]
    original_blocks = [
        "The notes define RAG as retrieval followed by generation. [S1]",
        "- Index source material before answering. [S12]",
        "The retriever selects passages relevant to a query. [S21]",
        "- A generator uses retrieved passages as context. [S27]",
        "This step can ground the response in source material. [S29]",
        "- Generation uses retrieved passages as context. [S32]",
        "- Indexing creates passages for later retrieval.",
        "A vector index can support passage retrieval.",
        "- Retrieval selects passages relevant to a query.",
        "The selected passages are included as generation context.",
        "- The answer is grounded in retrieved evidence.",
        "The generated response uses that evidence.",
        "- Source IDs identify the cited evidence.",
    ]
    initial_answer = "## Summary\n\n" + "\n\n".join(original_blocks)
    repaired_blocks = [
        ("B7", "Indexing creates passages for later retrieval. [S3]"),
        ("B8", "A vector index can support passage retrieval. [S4]"),
        ("B9", "Retrieval selects passages relevant to a query. [S5]"),
        ("B10", "The selected passages are included as generation context. [S6]"),
        ("B11", "The answer is grounded in retrieved evidence. [S7]"),
        ("B12", "The generated response uses that evidence. [S8]"),
        ("B13", "Source IDs identify the cited evidence. [S9]"),
    ]
    provider, calls = _fake_provider(
        monkeypatch,
        [
            _response(initial_answer),
            _repair_response(*repaired_blocks),
        ],
    )
    monkeypatch.setattr(llm_module, "provider", provider)
    evidence_by_source = {
        1: "The notes define RAG as retrieval followed by generation.",
        3: "Indexing creates passages for later retrieval.",
        4: "A vector index can support passage retrieval.",
        5: "Retrieval selects passages relevant to a query.",
        6: "Selected passages are included as generation context.",
        7: "The answer is grounded in retrieved evidence.",
        8: "The generated response uses retrieved evidence.",
        9: "Source IDs identify the cited evidence.",
        12: "Index source material before answering.",
        21: "The retriever selects passages relevant to a query.",
        27: "A generator uses retrieved passages as context.",
        29: "Retrieved evidence can ground the response.",
        32: "Generation uses retrieved passages as context.",
    }

    answer, mode = llm_module.generate_answer(
        "Summarize the document's RAG process.",
        [
            {
                "filename": "synthetic-notes.pdf",
                "chunk_index": index,
                "text": evidence_by_source.get(index + 1, f"Unrelated synthetic passage {index + 1}."),
                "score": 0.9,
            }
            for index in range(33)
        ],
        require_provider=True,
    )

    assert mode == "gemini_cited_answer"
    assert answer.count("[S") == 13
    assert "The notes define RAG as retrieval followed by generation. [S1]" in answer
    assert len(calls) == 2
    repair_payload = json.loads(calls[1]["contents"].split("<uncited_blocks>\n", 1)[1].split(
        "\n</uncited_blocks>", 1,
    )[0])
    assert [item["block_id"] for item in repair_payload["blocks"]] == [
        "B7", "B8", "B9", "B10", "B11", "B12", "B13",
    ]
    assert all(f"[S{source_id}]" not in repair_payload["blocks"][0]["text"] for source_id in source_ids)
    assert llm_module._citation_validation(answer, {f"S{index}": {} for index in range(1, 34)})["valid"]


def test_citation_repair_preserves_supported_content_and_rejects_worsened_blocks(monkeypatch):
    import app.llm as llm_module

    valid_paragraph = "The notes say RAG retrieves passages for a query. [S1]"
    valid_bullet = "- Retrieved passages provide context to generation. [S2]"
    initial = f"## Summary\n{valid_paragraph}\n{valid_bullet}\n- Uncited fact."
    provider, calls = _fake_provider(
        monkeypatch,
        [
            _response(initial),
            _repair_response(("B3", "The system also uses an unsupported vector database. [S9]")),
        ],
    )
    monkeypatch.setattr(llm_module, "provider", provider)

    with pytest.raises(ProviderError) as error:
        llm_module.generate_answer(
            "Summarize the notes.",
            [
                {"filename": "notes.pdf", "chunk_index": 0, "text": "RAG retrieves passages for a query.", "score": 0.9},
                {"filename": "notes.pdf", "chunk_index": 1, "text": "Retrieved passages provide context to generation.", "score": 0.8},
            ],
            require_provider=True,
        )

    assert error.value.code == "ungrounded_provider_response"
    assert error.value.metadata["unknown_citation_ids"] == ["S9"]
    assert error.value.metadata["repair_attempted"] is True
    assert len(calls) == 2
    # Only the uncited target block is sent to repair; cited paragraphs remain in the
    # original response and are preserved by the merger.
    repair_payload = json.loads(calls[1]["contents"].split("<uncited_blocks>\n", 1)[1].split(
        "\n</uncited_blocks>", 1,
    )[0])
    assert repair_payload["blocks"] == [{
        "block_id": "B3",
        "kind": "list_item",
        "text": "Uncited fact.",
    }]


def test_citation_repair_rejects_growth_from_seven_to_ten_list_items(monkeypatch):
    import app.llm as llm_module

    answer_text = "\n".join([
        "## Summary",
        "- Supported point. [S1]",
        *[f"- Uncited point {index}." for index in range(1, 8)],
    ])
    replacement_blocks = [
        ("B2", "Rewritten point. [S1]\n- Added unsupported point. [S1]\n- Added another point. [S1]\n- Added a third point. [S1]"),
        *[(f"B{index}", f"Rewritten point {index}. [S1]") for index in range(3, 9)],
    ]
    provider, _calls = _fake_provider(
        monkeypatch,
        [_response(answer_text), _repair_response(*replacement_blocks)],
    )
    monkeypatch.setattr(llm_module, "provider", provider)

    with pytest.raises(ProviderError) as error:
        llm_module.generate_answer(
            "Summarize the document.",
            [{"filename": "notes.pdf", "chunk_index": 0, "text": "Supported point.", "score": 0.9}],
            require_provider=True,
        )

    assert error.value.code == "citation_repair_failed"
    assert error.value.metadata["repair_attempted"] is True
    assert error.value.metadata["repair_error_code"] == "invalid_repair_format"
    assert error.value.metadata["initial_diagnostics"]["uncited_content_block_count"] == 7


def test_gemini_rejects_uncited_plain_text_lead_in_before_cited_list():
    import app.llm as llm_module

    diagnostics = llm_module._citation_validation(
        "The key steps are:\n- Retrieve relevant passages. [S1]",
        {"S1": {}},
    )

    assert diagnostics["valid"] is False
    assert diagnostics["has_uncited_content_lines"] is True
    assert diagnostics["citation_ids_found"] == ["S1"]


def test_gemini_soft_wrapped_paragraph_accepts_citation_in_same_paragraph(monkeypatch):
    import app.llm as llm_module

    answer_text = (
        "Retrieval-Augmented Generation retrieves relevant passages\n"
        "and uses them to ground the generated response. [S1]"
    )
    provider, _calls = _fake_provider(monkeypatch, _response(answer_text))
    monkeypatch.setattr(llm_module, "provider", provider)

    answer, mode = llm_module.generate_answer(
        "What is RAG?",
        [{"filename": "notes.pdf", "chunk_index": 0, "text": "RAG retrieves passages.", "score": 0.8}],
        require_provider=True,
    )

    assert mode == "gemini_cited_answer"
    assert answer == answer_text


def test_gemini_citation_on_later_sentence_does_not_cover_uncited_claim(monkeypatch):
    import app.llm as llm_module

    answer_text = "The policy covers flooding.\n\nThe policy covers wind damage. [S1]"
    provider, _calls = _fake_provider(
        monkeypatch,
        [_response(answer_text), _repair_response(("B1", "The policy covers flooding."))],
    )
    monkeypatch.setattr(llm_module, "provider", provider)

    with pytest.raises(ProviderError) as error:
        llm_module.generate_answer(
            "What does this policy cover?",
            [{"filename": "policy.pdf", "chunk_index": 0, "text": "Wind damage is covered.", "score": 0.8}],
            require_provider=True,
        )

    assert error.value.code == "ungrounded_provider_response"
    assert error.value.metadata["has_uncited_content_lines"] is True
    assert error.value.metadata["uncited_content_line_numbers"] == [1]


def test_gemini_rejects_unknown_citation_ids(monkeypatch):
    import app.llm as llm_module

    provider, _calls = _fake_provider(
        monkeypatch,
        [
            _response("The policy covers flooding. [S9]"),
            _repair_response(("B1", "The policy covers flooding. [S9]")),
        ],
    )
    monkeypatch.setattr(llm_module, "provider", provider)

    with pytest.raises(ProviderError) as error:
        llm_module.generate_answer(
            "What does this policy cover?",
            [{"filename": "policy.pdf", "chunk_index": 0, "text": "Wind damage is covered.", "score": 0.8}],
            require_provider=True,
        )

    assert error.value.code == "ungrounded_provider_response"
    assert error.value.metadata["unknown_citation_ids"] == ["S9"]
    assert error.value.metadata["repair_attempted"] is True


def test_gemini_repairs_missing_citation_once_and_revalidates(monkeypatch):
    import app.llm as llm_module

    provider, calls = _fake_provider(
        monkeypatch,
        [
            _response("The policy covers wind damage."),
            _repair_response(("B1", "The policy covers wind damage. [S1]")),
        ],
    )
    monkeypatch.setattr(llm_module, "provider", provider)

    answer, mode = llm_module.generate_answer(
        "What does this policy cover?",
        [{"filename": "policy.pdf", "chunk_index": 0, "text": "Wind damage is covered.", "score": 0.8}],
        require_provider=True,
    )

    assert mode == "gemini_cited_answer"
    assert answer == "The policy covers wind damage. [S1]"
    assert len(calls) == 2
    assert "[S1] filename=" in calls[0]["contents"]
    assert "[S1] filename=" in calls[1]["contents"]
    assert "uncited_blocks" in calls[1]["contents"]
    assert "preserved separately" in calls[1]["contents"]
    assert '"block_id": "B1"' in calls[1]["contents"]


def test_gemini_rewrites_and_cites_each_supported_summary_bullet(monkeypatch):
    import app.llm as llm_module

    provider, calls = _fake_provider(
        monkeypatch,
        [
            _response(
                "## Summary\n"
                "- RAG retrieves relevant passages.\n"
                "- It uses evidence to generate an answer."
            ),
            _repair_response(
                ("B1", "RAG retrieves relevant passages. [S1]"),
                ("B2", "The response uses those passages as evidence. [S2]"),
            ),
        ],
    )
    monkeypatch.setattr(llm_module, "provider", provider)

    answer, mode = llm_module.generate_answer(
        "Summarize the document's RAG process.",
        [
            {"filename": "notes.pdf", "chunk_index": 0, "text": "RAG retrieves relevant passages.", "score": 0.9},
            {"filename": "notes.pdf", "chunk_index": 1, "text": "The answer uses retrieved evidence.", "score": 0.8},
        ],
        require_provider=True,
    )

    assert mode == "gemini_cited_answer"
    assert "- RAG retrieves relevant passages. [S1]" in answer
    assert "- The response uses those passages as evidence. [S2]" in answer
    assert len(calls) == 2
    assert "Preserve supported information" in calls[1]["contents"]


def test_empty_gemini_response_is_reported_and_can_be_repaired(monkeypatch, caplog):
    import app.llm as llm_module

    provider, calls = _fake_provider(
        monkeypatch,
        [
            _response(""),
            _repair_response(("B1", "The policy covers wind damage. [S1]")),
        ],
    )
    monkeypatch.setattr(llm_module, "provider", provider)

    answer, mode = llm_module.generate_answer(
        "What does this policy cover?",
        [{"filename": "policy.pdf", "chunk_index": 0, "text": "Wind damage is covered.", "score": 0.8}],
        require_provider=True,
    )

    assert mode == "gemini_cited_answer"
    assert answer == "The policy covers wind damage. [S1]"
    assert len(calls) == 2
    assert "response_empty=True" in caplog.text
    assert "Wind damage is covered." not in caplog.text


def test_failed_citation_repair_does_not_accept_uncited_claim(monkeypatch, caplog):
    import app.llm as llm_module

    provider, _calls = _fake_provider(
        monkeypatch,
        [
            _response("The policy covers wind damage."),
            _repair_response(("B1", "The policy also covers flooding without source support.")),
        ],
    )
    monkeypatch.setattr(llm_module, "provider", provider)

    with pytest.raises(ProviderError) as error:
        llm_module.generate_answer(
            "What does this policy cover?",
            [{"filename": "policy.pdf", "chunk_index": 0, "text": "Wind damage is covered.", "score": 0.8}],
            require_provider=True,
        )

    assert error.value.code == "ungrounded_provider_response"
    assert error.value.metadata["repair_attempted"] is True
    assert error.value.metadata["has_uncited_content_lines"] is True
    assert error.value.metadata["initial_diagnostics"]["has_uncited_content_lines"] is True
    assert "The policy also covers flooding" not in caplog.text


def test_repair_provider_failure_returns_structured_error(monkeypatch):
    import app.llm as llm_module
    import app.providers as provider_module

    provider, _calls = _fake_provider(
        monkeypatch,
        [
            _response("The policy covers wind damage."),
            APIError(503, {"error": {"message": "provider unavailable"}}),
        ],
    )
    monkeypatch.setattr(llm_module, "provider", provider)
    monkeypatch.setattr(provider_module, "GEMINI_MAX_RETRIES", 0)

    with pytest.raises(ProviderError) as error:
        llm_module.generate_answer(
            "What does this policy cover?",
            [{"filename": "policy.pdf", "chunk_index": 0, "text": "Wind damage is covered.", "score": 0.8}],
            require_provider=True,
        )

    assert error.value.code == "citation_repair_failed"
    assert error.value.metadata["repair_attempted"] is True
    assert error.value.metadata["repair_error_code"] == "provider_unavailable"


def test_gemini_explicit_insufficient_evidence_is_not_a_citation_failure(monkeypatch):
    import app.llm as llm_module

    provider, _calls = _fake_provider(monkeypatch, _response("INSUFFICIENT_EVIDENCE"))
    monkeypatch.setattr(llm_module, "provider", provider)

    answer, mode = llm_module.generate_answer(
        "Does this policy cover flood damage?",
        [{"filename": "policy.pdf", "chunk_index": 0, "text": "The policy covers wind damage.", "score": 0.8}],
        require_provider=True,
    )

    assert mode == "insufficient_context"
    assert answer == llm_module.INSUFFICIENT_EVIDENCE_ANSWER


def test_general_gemini_answer_has_no_document_context_or_citations(monkeypatch):
    import app.llm as llm_module

    provider, calls = _fake_provider(monkeypatch, _response("Paris is the capital of France."))
    monkeypatch.setattr(llm_module, "provider", provider)

    answer, mode = llm_module.generate_general_answer("What is the capital of France?")

    assert (answer, mode) == ("Paris is the capital of France.", "general_ai")
    assert "Evidence:" not in calls[0]["contents"]
    assert "Do not cite or invent" in calls[0]["config"].system_instruction


def test_general_gemini_answer_rejects_fabricated_document_citation(monkeypatch):
    import app.llm as llm_module

    provider, _calls = _fake_provider(monkeypatch, _response("Paris is the capital. [S1]"))
    monkeypatch.setattr(llm_module, "provider", provider)

    with pytest.raises(ProviderError) as error:
        llm_module.generate_general_answer("What is the capital of France?")

    assert error.value.code == "unsupported_general_citation"


def test_gemini_extraction_keeps_evidence_and_rejects_hallucinations(monkeypatch):
    import app.llm as llm_module
    from app.models import ExtractedEntity, ExtractedRecord, ExtractedRelationship

    source = "Claim CLM-501 is linked to Policy POL-501."
    record = ExtractedRecord(
        summary_quote=source,
        entities=[
            ExtractedEntity(name="CLM-501", type="CLAIM", evidence_quote="Claim CLM-501"),
            ExtractedEntity(name="POL-501", type="POLICY", evidence_quote="Policy POL-501"),
            ExtractedEntity(name="CLM-999", type="CLAIM", evidence_quote="Claim CLM-999"),
        ],
        relationships=[
            ExtractedRelationship(
                source="CLM-501",
                relation="LINKED_TO",
                target="POL-501",
                evidence_quote=source,
            ),
        ],
    )
    provider = _fake_provider(monkeypatch, _response(record.model_dump_json()))[0]
    monkeypatch.setattr(llm_module, "provider", provider)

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

    assert result["metadata"]["extraction_mode"] == "gemini_structured"
    assert [entity["name"] for entity in result["entities"]] == ["CLM-501", "POL-501"]
    assert result["metadata"]["rejected_entities"] == 1
    assert result["relationships"][0]["evidence"]["source_chunk_id"] == "chunk-501"
