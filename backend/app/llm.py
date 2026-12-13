import json
import logging
import re
from typing import Any

from pydantic import BaseModel, Field

from .config import RAG_MAX_CONTEXT_CHARS
from .knowledge_graph import RELATION_CUES, extract_entities, extract_explicit_relationships
from .models import ExtractedRecord
from .providers import ProviderError, ProviderNotConfigured, provider

logger = logging.getLogger("insuregraph.llm")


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


def _citation_validation(
    answer: str | None,
    sources: dict[str, dict[str, Any]],
    *,
    require_trailing_citation: bool = True,
) -> dict[str, Any]:
    text = answer if isinstance(answer, str) else ""
    response_empty = not text.strip()
    citation_pattern = re.compile(r"\[(S\d+)\]")
    table_separator = re.compile(r"^\|?[\s:|-]+\|?$")
    list_marker = re.compile(r"^(?P<indent>[ \t]*)(?:[-*+]|\d+[.)])\s+")
    heading = re.compile(r"^#{1,6}\s+\S")
    horizontal_rule = re.compile(r"^(?:(?:\*\s*){3,}|(?:-\s*){3,}|(?:_\s*){3,})$")
    setext_heading = re.compile(r"^(?:=+|-{3,})$")
    blocks: list[dict[str, Any]] = []
    current_lines: list[str] = []
    current_line_numbers: list[int] = []
    current_kind: str | None = None
    current_indent = 0
    in_code_block = False

    def flush_block() -> None:
        nonlocal current_lines, current_line_numbers, current_kind, current_indent
        if current_lines:
            blocks.append({
                "kind": current_kind,
                "lines": current_lines,
                "line_numbers": current_line_numbers,
            })
        current_lines = []
        current_line_numbers = []
        current_kind = None
        current_indent = 0

    lines = text.splitlines()
    for index, raw_line in enumerate(lines):
        line = raw_line.rstrip()
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_block()
            in_code_block = not in_code_block
            continue
        if in_code_block:
            if current_kind is None:
                current_kind = "code_block"
            current_lines.append(line)
            current_line_numbers.append(index + 1)
            continue
        if not stripped:
            flush_block()
            continue
        if (
            index + 1 < len(lines)
            and setext_heading.fullmatch(lines[index + 1].strip())
            and not list_marker.match(line)
        ):
            flush_block()
            continue
        if (
            heading.match(stripped)
            or horizontal_rule.fullmatch(stripped)
            or table_separator.fullmatch(stripped)
        ):
            flush_block()
            continue
        if stripped.startswith("|"):
            flush_block()
            if (
                index + 1 < len(lines)
                and table_separator.fullmatch(lines[index + 1].strip())
            ):
                continue
            blocks.append({
                "kind": "table_row",
                "lines": [line],
                "line_numbers": [index + 1],
            })
            continue
        marker_match = list_marker.match(line)
        if marker_match:
            flush_block()
            current_lines = [line]
            current_line_numbers = [index + 1]
            current_kind = "list_item"
            current_indent = len(marker_match.group("indent").expandtabs(4))
            continue
        if current_kind == "list_item":
            line_indent = len(line) - len(line.lstrip(" \t"))
            if line_indent > current_indent:
                current_lines.append(line)
                current_line_numbers.append(index + 1)
                continue
            flush_block()
        if current_kind is None:
            current_kind = "paragraph"
        current_lines.append(line)
        current_line_numbers.append(index + 1)
    flush_block()

    citation_ids_found = set(citation_pattern.findall(text))
    unknown_citation_ids = citation_ids_found.difference(sources)
    uncited_content_line_numbers: set[int] = set()
    uncited_content_blocks: list[dict[str, Any]] = []
    cited_content = False
    for block_index, block in enumerate(blocks, start=1):
        block_lines = block["lines"]
        block_text = "\n".join(block_lines)
        content_line_numbers = []
        for line_index, line in enumerate(block_lines):
            without_citations = citation_pattern.sub("", line)
            without_citations = re.sub(r"^\s*>\s?", "", without_citations)
            if block["kind"] == "list_item" and line_index == 0:
                without_citations = list_marker.sub("", without_citations)
            if block["kind"] == "table_row":
                without_citations = without_citations.replace("|", " ")
            if _normalized(without_citations):
                content_line_numbers.append(block["line_numbers"][line_index])
        if not content_line_numbers:
            continue

        terminal_text = block_text.strip()
        if block["kind"] == "table_row":
            terminal_text = terminal_text.rstrip().removesuffix("|").rstrip()
        terminal_match = re.search(
            r"((?:\s*\[S\d+\])+)(?:[.!?])?\s*$",
            terminal_text,
        )
        terminal_citations = (
            set(citation_pattern.findall(terminal_match.group(1)))
            if terminal_match
            else set()
        )
        block_citations = set(citation_pattern.findall(block_text))
        if not require_trailing_citation and block_citations.intersection(sources):
            uncited_sentence_lines = []
            for line_index, line in enumerate(block_lines):
                if citation_pattern.search(line):
                    continue
                without_citations = re.sub(r"^\s*>\s?", "", line)
                if block["kind"] == "list_item" and line_index == 0:
                    without_citations = list_marker.sub("", without_citations)
                if block["kind"] == "table_row":
                    without_citations = without_citations.replace("|", " ")
                if not _normalized(without_citations):
                    continue
                next_line_has_only_citation = False
                if line_index + 1 < len(block_lines):
                    next_line = block_lines[line_index + 1]
                    next_content = citation_pattern.sub("", next_line)
                    next_content = re.sub(r"^\s*>\s?", "", next_content)
                    next_line_has_only_citation = (
                        bool(citation_pattern.search(next_line))
                        and not _normalized(next_content.replace("|", " "))
                    )
                if (
                    re.search(r"[.!?][\"')\]]*\s*$", without_citations)
                    and not next_line_has_only_citation
                ):
                    uncited_sentence_lines.append(block["line_numbers"][line_index])
            if uncited_sentence_lines:
                uncited_content_line_numbers.update(uncited_sentence_lines)
                uncited_content_blocks.append({
                    "block_index": block_index,
                    "kind": block["kind"],
                    "line_numbers": uncited_sentence_lines,
                    "block_line_numbers": block["line_numbers"],
                })
            else:
                cited_content = True
            continue
        valid_citations = terminal_citations if require_trailing_citation else block_citations
        if valid_citations.intersection(sources):
            cited_content = True
        else:
            uncited_content_line_numbers.update(content_line_numbers)
            uncited_content_blocks.append({
                "block_index": block_index,
                "kind": block["kind"],
                "line_numbers": content_line_numbers,
                "block_line_numbers": block["line_numbers"],
            })

    citation_ids = sorted(citation_ids_found, key=lambda value: int(value[1:]))
    unknown_ids = sorted(unknown_citation_ids, key=lambda value: int(value[1:]))
    uncited_line_numbers = sorted(uncited_content_line_numbers)
    diagnostics = {
        "source_count": len(sources),
        "citation_ids_found": citation_ids,
        "unknown_citation_ids": unknown_ids,
        "has_uncited_content_lines": bool(uncited_line_numbers),
        "uncited_content_line_count": len(uncited_line_numbers),
        "uncited_content_line_numbers": uncited_line_numbers,
        "uncited_content_block_count": len(uncited_content_blocks),
        "uncited_content_blocks": uncited_content_blocks,
        "response_empty": response_empty,
        "valid": (
            not response_empty
            and cited_content
            and not unknown_ids
            and not uncited_line_numbers
            and not in_code_block
        ),
    }
    return diagnostics


def _log_citation_diagnostics(
    event: str,
    diagnostics: dict[str, Any],
    *,
    repair_attempted: bool,
    repair_succeeded: bool,
) -> None:
    logger.warning(
        "Citation validation %s: source_count=%d citation_ids_found=%s "
        "unknown_citation_ids=%s has_uncited_content_lines=%s "
        "uncited_content_line_count=%d uncited_content_blocks=%s "
        "response_empty=%s repair_attempted=%s "
        "repair_succeeded=%s",
        event,
        diagnostics["source_count"],
        diagnostics["citation_ids_found"],
        diagnostics["unknown_citation_ids"],
        diagnostics["has_uncited_content_lines"],
        diagnostics["uncited_content_line_count"],
        diagnostics["uncited_content_blocks"],
        diagnostics["response_empty"],
        repair_attempted,
        repair_succeeded,
    )


def _citation_error_metadata(
    diagnostics: dict[str, Any],
    *,
    repair_attempted: bool,
    repair_succeeded: bool = False,
    repair_error_code: str | None = None,
) -> dict[str, Any]:
    metadata = {
        key: value
        for key, value in diagnostics.items()
        if key != "valid"
    }
    metadata.update({
        "repair_attempted": repair_attempted,
        "repair_succeeded": repair_succeeded,
    })
    if repair_error_code:
        metadata["repair_error_code"] = repair_error_code
    return metadata


def _citation_repair_blocks(answer: str, diagnostics: dict[str, Any]) -> list[dict[str, Any]]:
    if diagnostics["response_empty"]:
        return [{"block_id": "B1", "kind": "answer", "text": "", "line_numbers": []}]

    lines = answer.splitlines()
    list_marker = re.compile(r"^(?P<indent>[ \t]*)(?:[-*+]|\d+[.)])\s+")
    repair_blocks = []
    for block in diagnostics["uncited_content_blocks"]:
        line_numbers = block.get("block_line_numbers", block["line_numbers"])
        if not line_numbers or any(line_number < 1 or line_number > len(lines) for line_number in line_numbers):
            raise ValueError("Citation diagnostics contain invalid block line positions.")
        block_lines = [lines[line_number - 1] for line_number in line_numbers]
        if block["kind"] == "list_item":
            marker_match = list_marker.match(block_lines[0])
            if not marker_match:
                raise ValueError("Uncited list item is missing its Markdown marker.")
            block_lines[0] = list_marker.sub("", block_lines[0], count=1)
            block_lines = [block_lines[0].strip(), *(line.strip() for line in block_lines[1:])]
        else:
            block_lines = [line.strip() for line in block_lines]
        repair_blocks.append({
            "block_id": f"B{block['block_index']}",
            "kind": block["kind"],
            "text": "\n".join(block_lines),
            "line_numbers": line_numbers,
        })
    if not repair_blocks:
        raise ValueError("No repairable content blocks were identified.")
    return repair_blocks


def _apply_citation_repairs(answer: str, repair_response: str, blocks: list[dict[str, Any]]) -> str:
    payload = json.loads(repair_response)
    if not isinstance(payload, dict) or set(payload) != {"blocks"} or not isinstance(payload["blocks"], list):
        raise ValueError("Citation repair response must contain a blocks array.")

    expected_ids = {block["block_id"] for block in blocks}
    repaired_by_id: dict[str, str] = {}
    for item in payload["blocks"]:
        if (
            not isinstance(item, dict)
            or set(item) != {"block_id", "text"}
            or not isinstance(item["block_id"], str)
            or not isinstance(item["text"], str)
            or item["block_id"] in repaired_by_id
        ):
            raise ValueError("Citation repair response contains an invalid block.")
        repaired_by_id[item["block_id"]] = item["text"]
    if set(repaired_by_id) != expected_ids:
        raise ValueError("Citation repair response does not match the requested blocks.")

    if blocks[0]["kind"] == "answer":
        if len(blocks) != 1 or blocks[0]["block_id"] != "B1":
            raise ValueError("Full-answer repair must contain only one answer block.")
        return repaired_by_id["B1"].strip()

    source_lines = answer.splitlines()
    replaced_lines: dict[int, list[str]] = {}
    removed_lines: set[int] = set()
    list_marker = re.compile(r"^(?P<indent>[ \t]*)(?:[-*+]|\d+[.)])\s+")
    heading = re.compile(r"^#{1,6}\s+\S")
    table_separator = re.compile(r"^\|?[\s:|-]+\|?$")
    horizontal_rule = re.compile(r"^(?:(?:\*\s*){3,}|(?:-\s*){3,}|(?:_\s*){3,})$")

    for block in blocks:
        line_numbers = block["line_numbers"]
        if any(line_number < 1 or line_number > len(source_lines) for line_number in line_numbers):
            raise ValueError("Citation repair block positions are invalid.")
        if any(line_number - 1 in removed_lines or line_number - 1 in replaced_lines for line_number in line_numbers):
            raise ValueError("Citation repair blocks overlap.")

        replacement = repaired_by_id[block["block_id"]].strip()
        replacement_lines = replacement.splitlines() if replacement else []
        if replacement and (
            len(replacement_lines) != 1
            or any(not line.strip() for line in replacement_lines)
            or (
                block["kind"] == "list_item"
                and any(list_marker.match(line) for line in replacement_lines)
            )
        ):
            raise ValueError("A repaired block must remain one concise Markdown line.")

        if replacement_lines and block["kind"] == "paragraph" and any(
            heading.match(line.strip())
            or list_marker.match(line)
            or line.strip().startswith("|")
            or table_separator.fullmatch(line.strip())
            or horizontal_rule.fullmatch(line.strip())
            for line in replacement_lines
        ):
            raise ValueError("A repaired paragraph cannot change into a structural Markdown block.")
        if replacement_lines and block["kind"] == "table_row" and (
            len(replacement_lines) != 1
            or not replacement_lines[0].strip().startswith("|")
            or table_separator.fullmatch(replacement_lines[0].strip())
        ):
            raise ValueError("A repaired table block must remain one data row.")
        if replacement_lines and replacement_lines[0].lstrip().startswith("```"):
            raise ValueError("A repaired block cannot introduce a Markdown code fence.")

        start = line_numbers[0] - 1
        if block["kind"] == "list_item" and replacement_lines:
            marker_match = list_marker.match(source_lines[start])
            if not marker_match:
                raise ValueError("Original list item marker could not be preserved.")
            marker = marker_match.group(0)
            continuation_indent = " " * (len(marker_match.group("indent").expandtabs(4)) + 2)
            replacement_lines = [
                marker + replacement_lines[0].strip(),
                *(continuation_indent + line.strip() for line in replacement_lines[1:]),
            ]
        replaced_lines[start] = replacement_lines
        removed_lines.update(line_number - 1 for line_number in line_numbers[1:])
        if not replacement_lines:
            removed_lines.add(start)

    merged_lines = []
    for line_index, line in enumerate(source_lines):
        if line_index in removed_lines:
            continue
        merged_lines.extend(replaced_lines.get(line_index, [line]))
    return "\n".join(merged_lines).strip()


def _repair_gemini_citations(
    question: str,
    context: str,
    response: str,
    sources: dict[str, dict[str, Any]],
    initial_diagnostics: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    repair_method = getattr(provider, "repair_answer", None)
    if not callable(repair_method):
        return None
    try:
        blocks = _citation_repair_blocks(response, initial_diagnostics)
        repair_request = json.dumps(
            {
                "blocks": [
                    {
                        "block_id": block["block_id"],
                        "kind": block["kind"],
                        "text": block["text"],
                    }
                    for block in blocks
                ]
            },
            ensure_ascii=False,
        )
        repair_response = repair_method(question, context, repair_request)
    except ProviderError as exc:
        metadata = _citation_error_metadata(
            initial_diagnostics,
            repair_attempted=True,
            repair_error_code=exc.code,
        )
        if exc.metadata.get("response_empty") is True:
            metadata["repair_response_empty"] = True
        _log_citation_diagnostics(
            "repair_failed",
            initial_diagnostics,
            repair_attempted=True,
            repair_succeeded=False,
        )
        raise ProviderError(
            "citation_repair_failed",
            "Gemini could not repair the answer's source citations.",
            exc.retryable,
            metadata,
        ) from exc
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        metadata = _citation_error_metadata(
            initial_diagnostics,
            repair_attempted=False,
            repair_error_code="invalid_repair_input",
        )
        raise ProviderError(
            "citation_repair_failed",
            "Gemini citation repair could not be prepared safely.",
            metadata=metadata,
        ) from exc
    try:
        repaired = _apply_citation_repairs(response, repair_response, blocks)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        metadata = _citation_error_metadata(
            initial_diagnostics,
            repair_attempted=True,
            repair_error_code="invalid_repair_format",
        )
        metadata["initial_diagnostics"] = _citation_error_metadata(
            initial_diagnostics,
            repair_attempted=False,
        )
        _log_citation_diagnostics(
            "repair_failed",
            initial_diagnostics,
            repair_attempted=True,
            repair_succeeded=False,
        )
        raise ProviderError(
            "citation_repair_failed",
            "Gemini returned an invalid citation-repair structure.",
            metadata=metadata,
        ) from exc
    repaired_diagnostics = _citation_validation(repaired, sources)
    if repaired_diagnostics["valid"]:
        _log_citation_diagnostics(
            "repaired",
            repaired_diagnostics,
            repair_attempted=True,
            repair_succeeded=True,
        )
        return repaired, repaired_diagnostics
    return repaired, repaired_diagnostics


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
    try:
        response = provider.answer(question, context)
    except ProviderError as exc:
        if provider.name != "gemini" or exc.code != "empty_provider_response" or not require_provider:
            raise
        response = ""
    if isinstance(response, str) and _INSUFFICIENT_EVIDENCE_MARKER.fullmatch(response):
        return INSUFFICIENT_EVIDENCE_ANSWER, "insufficient_context"
    diagnostics = _citation_validation(
        response,
        sources,
        require_trailing_citation=provider.name == "gemini",
    )
    if not diagnostics["valid"]:
        _log_citation_diagnostics(
            "rejected",
            diagnostics,
            repair_attempted=False,
            repair_succeeded=False,
        )
        if require_provider:
            if provider.name == "gemini":
                repaired_result = _repair_gemini_citations(
                    question,
                    context,
                    response if isinstance(response, str) else "",
                    sources,
                    diagnostics,
                )
                if repaired_result is not None:
                    repaired, repaired_diagnostics = repaired_result
                    if _INSUFFICIENT_EVIDENCE_MARKER.fullmatch(repaired):
                        return INSUFFICIENT_EVIDENCE_ANSWER, "insufficient_context"
                    if repaired_diagnostics["valid"]:
                        return repaired, f"{provider.name}_cited_answer"
                    _log_citation_diagnostics(
                        "repair_rejected",
                        repaired_diagnostics,
                        repair_attempted=True,
                        repair_succeeded=False,
                    )
                    metadata = _citation_error_metadata(
                        repaired_diagnostics,
                        repair_attempted=True,
                    )
                    metadata["initial_diagnostics"] = _citation_error_metadata(
                        diagnostics,
                        repair_attempted=False,
                    )
                    raise ProviderError(
                        "ungrounded_provider_response",
                        "Gemini response did not contain valid citations after one repair attempt.",
                        metadata=metadata,
                    )
            raise ProviderError(
                "ungrounded_provider_response",
                f"{provider.name.title()} response did not contain valid citations to retrieved sources.",
                metadata=_citation_error_metadata(
                    diagnostics,
                    repair_attempted=False,
                ),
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
