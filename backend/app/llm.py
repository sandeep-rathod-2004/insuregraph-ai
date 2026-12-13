import re
from typing import Any

from pydantic import BaseModel, Field

from .config import RAG_MAX_CONTEXT_CHARS
from .knowledge_graph import RELATION_CUES, extract_entities, extract_explicit_relationships
from .models import ExtractedRecord
from .providers import ProviderError, ProviderNotConfigured, provider


INSUFFICIENT_EVIDENCE_ANSWER = (
    "The uploaded documents do not contain sufficient relevant information to answer this question."
)
_INSUFFICIENT_EVIDENCE_MARKER = re.compile(
    r"^\s*INSUFFICIENT_EVIDENCE(?:\s*:\s*.*)?$",
    flags=re.IGNORECASE | re.DOTALL,
)
_DOCUMENT_REFERENCE_PATTERNS = (
    re.compile(
        r"\b(?:my|this|that|the|uploaded|attached|above)\s+"
        r"(?:insurance\s+)?(?:policy|claim|coverage|premium|deductible|"
        r"exclusion|limit|beneficiary|endorsement|certificate|document|file)s?\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:according to|based on|from|in)\s+(?:(?:my|the|this|these|those|"
        r"uploaded|attached)\s+)?(?:documents?|files?|policies?|claims?|"
        r"coverage|insurance papers?)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b[\w][\w .()'-]{0,255}\.(?:pdf|docx?|pptx?|xlsx?|csv|txt|md|html?|rtf|"
        r"ya?ml|json|xml|log|png|jpe?g|tiff?|bmp|webp)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(r"\b(?:CLM|POL|CLAIM|POLICY)[-:# ]+[A-Z0-9][A-Z0-9-]*\b", flags=re.IGNORECASE),
)
_GENERAL_INSURANCE_CONCEPT = re.compile(
    r"^\s*(?:"
    r"(?:what\s+is|what's|define|explain)\s+(?:(?:a|an|the)\s+)?"
    r"|how\s+(?:does|do)\s+(?:(?:a|an|the)\s+)?"
    r")"
    r"(?:insurance\s+)?(?:policy|claim|coverage|premium|deductible|exclusion|"
    r"beneficiary|endorsement)\b"
    r"(?:.{0,80}\b(?:work|mean|means|function|operate)\b)?\s*\??\s*$",
    flags=re.IGNORECASE,
)
_INSURANCE_FACT_QUESTION = re.compile(
    r"\b(?:what|which|who|when|where|how\s+much|does|is|was|are|has|have)\b"
    r".{0,120}\b(?:claim|policy|coverage|premium|deductible|exclusion|limit|"
    r"beneficiary|endorsement|insurer|effective date|expiration date)\b",
    flags=re.IGNORECASE,
)


class FaithfulnessJudge(BaseModel):
    faithfulness_score: int = Field(ge=1, le=5)
    relevance_score: int = Field(ge=1, le=5)
    reason: str = Field(min_length=1, max_length=2000)


def _normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def _find_quote(text: str, quote: str):
    parts = quote.split()
    if not text or not parts:
        return None
    pattern = r"\s+".join(re.escape(part) for part in parts)
    return re.search(pattern, text, flags=re.IGNORECASE)


def _source_reference(
    text: str,
    quote: str,
    document_id: str | None,
    source_chunks: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    match = _find_quote(text, quote)
    if match is None:
        return None
    matched_text = match.group(0)
    chunk_reference = next(
        (
            chunk for chunk in source_chunks or []
            if _normalized(matched_text) in _normalized(str(chunk.get("text", "")))
        ),
        None,
    )
    return {
        "text": matched_text,
        "source_document_id": document_id or (
            chunk_reference.get("document_id") if chunk_reference else None
        ),
        "source_chunk_id": chunk_reference.get("id") if chunk_reference else None,
        "source_chunk_index": chunk_reference.get("chunk_index") if chunk_reference else None,
        "start_char": match.start(),
        "end_char": match.end(),
    }


def _relationship_supported(
    source: str,
    relation: str,
    target: str,
    evidence: str,
) -> bool:
    relation_code = re.sub(r"[\s-]+", "_", relation.strip().upper())
    if source.casefold() == "document" and relation_code == "MENTIONS":
        return _normalized(target) in _normalized(evidence)
    cue = RELATION_CUES.get(relation_code)
    if cue is None or re.search(cue, evidence, flags=re.IGNORECASE) is None:
        return False
    evidence_terms = f" {_normalized(evidence)} "
    if f" {_normalized(source)} " not in evidence_terms:
        return False
    if f" {_normalized(target)} " not in evidence_terms:
        return False
    if relation_code == "COVERS" and re.search(
        r"\b(?:does not|doesn't|never|not)\s+(?:\w+\s+){0,2}cover\b",
        evidence,
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _format_context(
    contexts: list[dict[str, Any]],
    max_chars: int,
) -> tuple[str, dict[str, dict[str, Any]]]:
    blocks = []
    sources: dict[str, dict[str, Any]] = {}
    remaining = max_chars
    for chunk in contexts:
        source_id = f"S{len(sources) + 1}"
        header = (
            f"[{source_id}] filename={chunk.get('filename', 'unknown')!r}; "
            f"document_id={chunk.get('document_id', 'unknown')}; "
            f"chunk_id={chunk.get('id', 'unknown')}; "
            f"chunk={chunk.get('chunk_index', 'unknown')}\n<evidence>\n"
        )
        footer = "\n</evidence>"
        available = remaining - len(header) - len(footer)
        if available <= 0:
            break
        text = str(chunk.get("text", ""))[:available]
        if not text.strip():
            continue
        sources[source_id] = {**chunk, "text": text}
        blocks.append(header + text + footer)
        remaining -= len(blocks[-1]) + 2
        if len(text) < len(str(chunk.get("text", ""))):
            break
    return "\n\n".join(blocks), sources


def _has_supported_citations(answer: str, sources: dict[str, dict[str, Any]]) -> bool:
    lines = answer.splitlines()
    cited_content = False
    in_code_block = False
    citation_pattern = re.compile(r"\[(S\d+)\]")
    table_separator = re.compile(r"^\|?[\s:|-]+\|?$")
    for index, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block or re.match(r"^#{1,6}\s", line) or table_separator.fullmatch(line):
            continue
        if line.startswith("|") and index + 1 < len(lines) and table_separator.fullmatch(lines[index + 1].strip()):
            continue

        citation_ids = citation_pattern.findall(line)
        if not citation_ids or any(citation_id not in sources for citation_id in citation_ids):
            return False
        if not _normalized(citation_pattern.sub("", line)):
            return False
        cited_content = True
    return cited_content and not in_code_block


def is_document_specific_question(question: str) -> bool:
    if any(pattern.search(question) for pattern in _DOCUMENT_REFERENCE_PATTERNS):
        return True
    if _GENERAL_INSURANCE_CONCEPT.search(question):
        return False
    return bool(_INSURANCE_FACT_QUESTION.search(question))


def generate_general_answer(question: str) -> tuple[str, str]:
    if not provider.configured:
        key_name = "GEMINI_API_KEY" if provider.name == "gemini" else "OPENAI_API_KEY"
        raise ProviderNotConfigured(provider.name.title(), key_name)
    response = provider.general_answer(question).strip()
    if not response:
        raise ProviderError("empty_provider_response", f"{provider.name.title()} returned an empty answer.")
    if re.search(r"\[S\d+\]", response):
        raise ProviderError(
            "unsupported_general_citation",
            "General AI responses cannot cite uploaded-document sources.",
        )
    return response, "general_ai"


def generate_answer(
    question: str,
    contexts: list[dict[str, Any]],
    min_score: float = 0.0,
    max_context_chars: int | None = None,
    use_provider: bool = True,
    require_provider: bool = False,
) -> tuple[str, str]:
    eligible = []
    for chunk in contexts:
        raw_score = chunk.get("score", 1.0)
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            score = 0.0
        if score > 0.0 and score >= min_score:
            eligible.append(chunk)
    if not eligible:
        return (
            "I could not find supporting information in the indexed documents. "
            "Please upload relevant files or rephrase the question.",
            "insufficient_context",
        )

    context, sources = _format_context(
        eligible,
        max_context_chars if max_context_chars is not None else RAG_MAX_CONTEXT_CHARS,
    )
    if not use_provider:
        return local_answer(question, list(sources.values())), "local_extractive_provider_disabled"
    if not provider.configured:
        if require_provider:
            key_name = "GEMINI_API_KEY" if provider.name == "gemini" else "OPENAI_API_KEY"
            raise ProviderNotConfigured(provider.name.title(), key_name)
        return local_answer(question, list(sources.values())), "local_extractive_provider_not_configured"
    response = provider.answer(question, context)
    if _INSUFFICIENT_EVIDENCE_MARKER.fullmatch(response):
        return INSUFFICIENT_EVIDENCE_ANSWER, "insufficient_context"
    if not _has_supported_citations(response, sources):
        if require_provider:
            raise ProviderError(
                "ungrounded_provider_response",
                f"{provider.name.title()} response did not contain valid citations to retrieved sources.",
            )
        return local_answer(question, list(sources.values())), "local_extractive_grounding_fallback"
    return response, f"{provider.name}_cited_answer"


def local_answer(_question: str, contexts: list[dict[str, Any]]) -> str:
    if not contexts:
        return "I could not find supporting information in the indexed documents."
    return (
        "Configured AI answer generation is unavailable or not grounded; these are retrieved "
        "evidence excerpts, not a generated answer:\n"
        + "\n".join(
            f'[S{index}] Evidence excerpt from {chunk.get("filename", "unknown")} '
            f'· chunk {chunk.get("chunk_index", "unknown")}:\n"{str(chunk.get("text", ""))[:650]}"'
            for index, chunk in enumerate(contexts[:3], start=1)
        )
    )


def _heuristic_extract(
    text: str,
    filename: str,
    document_id: str | None,
    source_chunks: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    raw_entities = extract_entities(text)
    entities = []
    for entity in raw_entities:
        evidence = _source_reference(
            text, entity["evidence_text"], document_id, source_chunks
        )
        if evidence is None:
            continue
        entity_type = "ORGANIZATION" if entity["type"] == "ORG" else entity["type"]
        entities.append({
            "name": entity["name"],
            "type": entity_type,
            "evidence": evidence,
        })

    relationships = []
    for relationship in extract_explicit_relationships(text, raw_entities):
        evidence = _source_reference(
            text, relationship["evidence_text"], document_id, source_chunks
        )
        if evidence is None or not _relationship_supported(
            relationship["source"],
            relationship["relation"],
            relationship["target"],
            evidence["text"],
        ):
            continue
        relationships.append({
            "source": relationship["source"],
            "relation": relationship["relation"],
            "target": relationship["target"],
            "provenance": "extracted",
            "evidence": evidence,
        })

    summary_match = re.search(r".*?(?:[.!?](?:\s|$)|$)", text, flags=re.DOTALL)
    summary_quote = (summary_match.group(0) if summary_match else "")[:2000].strip()
    summary_evidence = _source_reference(
        text, summary_quote, document_id, source_chunks
    ) if summary_quote else None
    return {
        "title": filename,
        "summary": summary_evidence["text"] if summary_evidence else "",
        "summary_evidence": summary_evidence,
        "entities": entities,
        "relationships": relationships,
        "inferred_relationships": [],
        "metadata": {
            "extraction_mode": "heuristic",
            "confidence_scores_emitted": False,
            "relationship_policy": "Only explicit, pattern-supported relationships are emitted.",
        },
    }


def structured_extract(
    text: str,
    filename: str,
    document_id: str | None = None,
    source_chunks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return _heuristic_extract(text, filename, document_id, source_chunks)


def generate_structured_extract(
    text: str,
    filename: str,
    document_id: str | None = None,
    source_chunks: list[dict[str, Any]] | None = None,
    use_provider: bool = True,
) -> dict[str, Any]:
    if not use_provider:
        return structured_extract(text, filename, document_id, source_chunks)
    try:
        result = provider.structured(
            "Extract insurance-document facts as a concise exact quote, typed entities, "
            "and explicit relationships. Never infer facts or relationships from co-occurrence. "
            "Every entity and relationship must include an exact evidence_quote copied from the "
            "document. Entity types must use the supplied schema. Relationship labels must be "
            "supported by the wording in their evidence quote. Do not output confidence scores.\n"
            f"Filename: {filename}\nDocument:\n{text[:24000]}",
            ExtractedRecord,
        )
        fallback = structured_extract(text, filename, document_id, source_chunks)
        source_text = text[:24000]
        summary_reference = _source_reference(
            source_text, result.summary_quote, document_id, source_chunks
        )
        summary = summary_reference["text"] if summary_reference else fallback["summary"]

        accepted_entities = []
        entity_names: dict[str, str] = {}
        rejected_entities = duplicate_entities = 0
        for candidate in result.entities:
            name_key = _normalized(candidate.name)
            evidence = _source_reference(
                source_text, candidate.evidence_quote, document_id, source_chunks
            )
            if (
                evidence is None
                or not name_key
                or f" {name_key} " not in f" {_normalized(evidence['text'])} "
            ):
                rejected_entities += 1
                continue
            dedupe_key = (candidate.type, re.sub(r"\W+", "", name_key))
            if any(
                item["dedupe_key"] == dedupe_key for item in accepted_entities
            ):
                duplicate_entities += 1
                continue
            entity_names[name_key] = candidate.name
            accepted_entities.append({
                "dedupe_key": dedupe_key,
                "name": candidate.name,
                "type": candidate.type,
                "evidence": evidence,
            })

        relationships = []
        relationship_keys = set()
        rejected_relationships = duplicate_relationships = 0
        for candidate in result.relationships:
            source_key = _normalized(candidate.source)
            target_key = _normalized(candidate.target)
            evidence = _source_reference(
                source_text, candidate.evidence_quote, document_id, source_chunks
            )
            source = "document" if source_key == "document" else entity_names.get(source_key)
            target = entity_names.get(target_key)
            relation = re.sub(r"[\s-]+", "_", candidate.relation.strip().upper())
            if (
                evidence is None
                or source is None
                or target is None
                or not _relationship_supported(source, relation, target, evidence["text"])
            ):
                rejected_relationships += 1
                continue
            relationship_key = (
                _normalized(source),
                relation,
                _normalized(target),
            )
            if relationship_key in relationship_keys:
                duplicate_relationships += 1
                continue
            relationship_keys.add(relationship_key)
            relationships.append({
                "source": source,
                "relation": relation,
                "target": target,
                "provenance": "extracted",
                "evidence": evidence,
            })

        accepted_entities = [
            {key: value for key, value in item.items() if key != "dedupe_key"}
            for item in accepted_entities
        ]
        return {
            "title": filename,
            "summary": summary,
            "summary_evidence": summary_reference or fallback["summary_evidence"],
            "entities": accepted_entities,
            "relationships": relationships,
            "inferred_relationships": [],
            "metadata": {
                "extraction_mode": f"{provider.name}_structured",
                "confidence_scores_emitted": False,
                "input_truncated": len(text) > 24000,
                "rejected_entities": rejected_entities,
                "duplicate_entities": duplicate_entities,
                "rejected_relationships": rejected_relationships,
                "duplicate_relationships": duplicate_relationships,
                "relationship_policy": "Only explicit relationships with quoted source evidence are emitted.",
            },
        }
    except ProviderNotConfigured:
        return structured_extract(text, filename, document_id, source_chunks)
    except ProviderError as exc:
        heuristic = structured_extract(text, filename, document_id, source_chunks)
        heuristic["metadata"]["extraction_mode"] = "heuristic_provider_error"
        heuristic["metadata"]["provider_error"] = exc.code
        heuristic["metadata"]["provider_error_message"] = str(exc)
        return heuristic


def judge_answer(question: str, answer: str, context: str) -> dict[str, Any]:
    if provider.configured:
        try:
            result = provider.structured(
                "Score the answer using only the supplied evidence. Use the complete 1-5 "
                "scale for faithfulness and relevance: 1 means unsupported/irrelevant, "
                "3 means partially supported/relevant, and 5 means fully supported and "
                "directly relevant. Explain the scores briefly. This is advisory, not ground truth.\n"
                f"Question: {question}\nAnswer: {answer}\nEvidence:\n{context}",
                FaithfulnessJudge,
            )
            return {
                "score": result.faithfulness_score,
                "faithfulness_score": result.faithfulness_score,
                "relevance_score": result.relevance_score,
                "reason": result.reason,
                "method": "llm_judge_advisory",
            }
        except ProviderError as exc:
            return {
                "score": None,
                "faithfulness_score": None,
                "relevance_score": None,
                "reason": f"LLM judge unavailable ({exc.code}).",
                "method": "unavailable",
            }
    return {
        "score": None,
        "faithfulness_score": None,
        "relevance_score": None,
        "reason": "LLM judge is not configured; no semantic score was produced.",
        "method": "not_configured",
    }
