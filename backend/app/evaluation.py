import argparse
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any

from sklearn.metrics.pairwise import cosine_similarity

from .llm import (
    generate_answer,
    generate_structured_extract,
    judge_answer,
    local_answer,
)
from .knowledge_graph import extract_entities
from .models import (
    MAX_GOLDEN_DATASET_BYTES,
    EvaluationChunk,
    EvaluationExample,
    VersionedGoldenDataset,
)
from .providers import provider
from .retrieval import retriever


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def prf(expected, predicted):
    expected, predicted = set(expected), set(predicted)
    true_positive = len(expected & predicted)
    precision = true_positive / len(predicted) if predicted else (1.0 if not expected else 0.0)
    recall = true_positive / len(expected) if expected else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _mean(values):
    defined = [value for value in values if value is not None]
    return round(mean(defined), 4) if defined else None


def _entity_key(entity: dict[str, Any]) -> tuple[str, str]:
    entity_type = str(entity.get("type", "")).upper()
    if entity_type == "ORG":
        entity_type = "ORGANIZATION"
    return normalize(str(entity.get("name", ""))), entity_type


def _relationship_key(relationship: dict[str, Any]) -> tuple[str, str, str]:
    return (
        normalize(str(relationship.get("source", ""))),
        re.sub(r"[\s-]+", "_", str(relationship.get("relation", "")).upper()),
        normalize(str(relationship.get("target", ""))),
    )


def _ranked_relevance(
    item: dict[str, Any],
    retrieved: list[dict[str, Any]],
    k: int,
) -> tuple[float | None, float | None, float | None, str | None]:
    relevant_chunks = set(item.get("relevant_chunk_ids") or [])
    relevant_documents = set(item.get("relevant_document_ids") or [])
    if relevant_chunks:
        ranked_ids = [str(chunk.get("id", "")) for chunk in retrieved[:k]]
        relevant = relevant_chunks
        level = "chunk"
    elif relevant_documents:
        ranked_ids = list(dict.fromkeys(
            str(chunk.get("document_id", "")) for chunk in retrieved[:k]
        ))
        relevant = relevant_documents
        level = "document"
    else:
        return None, None, None, None

    hits = [identifier in relevant for identifier in ranked_ids]
    distinct_relevant_hits = len(set(ranked_ids) & relevant)
    precision = distinct_relevant_hits / k
    recall = distinct_relevant_hits / len(relevant)
    reciprocal_rank = next(
        (1.0 / rank for rank, is_relevant in enumerate(hits, start=1) if is_relevant),
        0.0,
    )
    return precision, recall, reciprocal_rank, level


def _semantic_similarity(expected: str, actual: str) -> float | None:
    if not expected.strip() or not actual.strip() or retriever.model is None:
        return None
    embeddings = retriever.model.encode([expected, actual])
    return float(cosine_similarity([embeddings[0]], [embeddings[1]])[0][0])


def _dataset_parts(
    dataset: list[dict[str, Any]] | dict[str, Any],
    chunks: list[dict[str, Any]] | None,
    dataset_version: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, str]:
    if isinstance(dataset, dict):
        payload = dict(dataset)
        if chunks is not None:
            payload["chunks"] = chunks
        validated = VersionedGoldenDataset.model_validate(payload)
        examples = [item.model_dump() for item in validated.examples]
        corpus = [item.model_dump() for item in validated.chunks]
        version = dataset_version or f"{validated.dataset_id}@{validated.version}"
        return examples, corpus, version
    if not isinstance(dataset, list):
        raise ValueError("Evaluation dataset must be a versioned object or a list of examples.")

    validated_examples = [EvaluationExample.model_validate(item) for item in dataset]
    validated_chunks = (
        [EvaluationChunk.model_validate(item) for item in chunks]
        if chunks is not None
        else []
    )
    VersionedGoldenDataset.validate_dataset_parts(
        validated_chunks,
        validated_examples,
    )
    normalized_chunks = (
        [item.model_dump() for item in validated_chunks]
        if chunks is not None
        else None
    )
    return (
        [item.model_dump() for item in validated_examples],
        normalized_chunks,
        dataset_version or "unversioned",
    )


def run_evaluation(
    dataset: list[dict[str, Any]] | dict[str, Any],
    chunks: list[dict[str, Any]] | None = None,
    owner_id: str | None = None,
    dataset_version: str | None = None,
    use_provider: bool = False,
) -> dict[str, Any]:
    if type(use_provider) is not bool:
        raise ValueError("use_provider must be a boolean opt-in.")
    examples, chunks, dataset_version = _dataset_parts(dataset, chunks, dataset_version)
    provider_configured = provider.configured
    rows = []
    keyword_precision, keyword_recall, keyword_f1 = [], [], []
    answer_entity_precision, answer_entity_recall, answer_entity_f1 = [], [], []
    extraction_entity_precision, extraction_entity_recall, extraction_entity_f1 = [], [], []
    relationship_precision, relationship_recall, relationship_f1 = [], [], []
    exact_matches, retrieval_precision, retrieval_recall, reciprocal_ranks = [], [], [], []
    retrieval_precision_at_5 = []
    semantic_similarities, lexical_faithfulness, lexical_relevance = [], [], []
    judge_faithfulness, judge_relevance, judge_methods = [], [], []
    extraction_statuses = []
    extraction_label_statuses = []
    provider_extraction_statuses = []
    generation_modes = []
    semantic_labeled_answers = 0

    for raw_item in examples:
        item = EvaluationExample.model_validate(raw_item).model_dump()
        top_k = item["top_k"]
        retrieved = retriever.search(
            item["question"],
            top_k=top_k,
            chunks=chunks,
            document_ids=None,
            owner_id=owner_id,
        )
        if use_provider:
            answer, generation_mode = generate_answer(
                item["question"],
                retrieved,
                min_score=item["min_score"],
                use_provider=True,
            )
        else:
            answer = local_answer(item["question"], [
                chunk for chunk in retrieved
                if float(chunk.get("score", 1.0)) > 0.0
                and float(chunk.get("score", 1.0)) >= item["min_score"]
            ])
            generation_mode = "local_extractive_provider_disabled"
        generation_modes.append(generation_mode)

        expected_terms = tokens(" ".join(item["expected_keywords"]))
        answer_terms = tokens(answer)
        if expected_terms:
            p, r, f = prf(expected_terms, answer_terms)
            keyword_precision.append(p)
            keyword_recall.append(r)
            keyword_f1.append(f)
        else:
            p = r = f = None

        expected_answer_entities = {
            normalize(entity) for entity in item["expected_entities"] if normalize(entity)
        }
        predicted_answer_entities = {
            normalize(entity["name"]) for entity in extract_entities(answer)
        }
        if expected_answer_entities:
            ep, er, ef = prf(expected_answer_entities, predicted_answer_entities)
            answer_entity_precision.append(ep)
            answer_entity_recall.append(er)
            answer_entity_f1.append(ef)
        else:
            ep = er = ef = None

        extraction_requested = (
            item["evaluate_extraction"]
            or bool(item["expected_extracted_entities"])
            or bool(item["expected_relationships"])
            or item["extraction_text"] is not None
        )
        extraction_result = None
        extraction_entity_p = extraction_entity_r = extraction_entity_f = None
        relationship_p = relationship_r = relationship_f = None
        if extraction_requested:
            source_text = (
                item["extraction_text"]
                if item["extraction_text"] is not None
                else "\n".join(str(chunk.get("text", "")) for chunk in retrieved)
            )
            if source_text or item["extraction_text"] is not None:
                extraction_result = generate_structured_extract(
                    source_text,
                    "evaluation-source.txt",
                    source_chunks=retrieved,
                    use_provider=use_provider and provider_configured,
                )
                extraction_mode = extraction_result["metadata"]["extraction_mode"]
                if not use_provider:
                    provider_extraction_statuses.append(
                        "skipped_opt_in_required_local_heuristic_used"
                    )
                    extraction_result["metadata"]["provider_stage_status"] = (
                        "skipped_opt_in_required_local_heuristic_used"
                    )
                elif not provider_configured:
                    extraction_mode = "heuristic_provider_not_configured"
                    extraction_result["metadata"]["extraction_mode"] = extraction_mode
                    provider_extraction_statuses.append("not_configured")
                    extraction_result["metadata"]["provider_stage_status"] = (
                        "not_configured_local_heuristic_used"
                    )
                elif extraction_mode.endswith("_structured"):
                    provider_extraction_statuses.append("completed")
                    extraction_result["metadata"]["provider_stage_status"] = "completed"
                elif extraction_mode == "heuristic_provider_error":
                    provider_extraction_statuses.append("provider_error_local_fallback")
                    extraction_result["metadata"]["provider_stage_status"] = (
                        "provider_error_local_heuristic_fallback"
                    )
                else:
                    provider_extraction_statuses.append("local_fallback")
                    extraction_result["metadata"]["provider_stage_status"] = (
                        "local_heuristic_fallback"
                    )
                expected_entities = {
                    _entity_key(entity) for entity in item["expected_extracted_entities"]
                }
                predicted_entities = {
                    _entity_key(entity) for entity in extraction_result["entities"]
                }
                if expected_entities:
                    extraction_entity_p, extraction_entity_r, extraction_entity_f = prf(
                        expected_entities, predicted_entities
                    )
                    extraction_entity_precision.append(extraction_entity_p)
                    extraction_entity_recall.append(extraction_entity_r)
                    extraction_entity_f1.append(extraction_entity_f)

                expected_relationships = {
                    _relationship_key(relation) for relation in item["expected_relationships"]
                }
                predicted_relationships = {
                    _relationship_key(relation) for relation in extraction_result["relationships"]
                }
                if expected_relationships:
                    relationship_p, relationship_r, relationship_f = prf(
                        expected_relationships, predicted_relationships
                    )
                    relationship_precision.append(relationship_p)
                    relationship_recall.append(relationship_r)
                    relationship_f1.append(relationship_f)
                extraction_label_statuses.append(
                    "labeled"
                    if expected_entities or expected_relationships
                    else "not_labeled"
                )
                extraction_statuses.append(extraction_result["metadata"]["extraction_mode"])
            else:
                extraction_label_statuses.append("no_source_context")
                extraction_statuses.append("no_source_context")
                provider_extraction_statuses.append("no_source_context")

        expected_answer = item["expected_answer"]
        semantic_labeled_answers += int(bool(expected_answer.strip()))
        exact = float(normalize(expected_answer) == normalize(answer)) if expected_answer.strip() else None
        if exact is not None:
            exact_matches.append(exact)

        rp, rr, mrr, relevance_level = _ranked_relevance(item, retrieved, top_k)
        if rp is not None:
            retrieval_precision.append(rp)
            retrieval_recall.append(rr)
            reciprocal_ranks.append(mrr)
            if top_k == 5:
                retrieval_precision_at_5.append(rp)

        context = "\n".join(str(chunk.get("text", "")) for chunk in retrieved)
        context_terms = tokens(context)
        faithfulness_overlap = (
            len(answer_terms & context_terms) / len(answer_terms) if answer_terms else 0.0
        )
        question_terms = tokens(item["question"])
        relevance_overlap = (
            len(question_terms & answer_terms) / len(question_terms) if question_terms else 0.0
        )
        lexical_faithfulness.append(faithfulness_overlap)
        lexical_relevance.append(relevance_overlap)

        similarity = _semantic_similarity(expected_answer, answer)
        if similarity is not None:
            semantic_similarities.append(similarity)

        if use_provider and provider_configured:
            judge = judge_answer(item["question"], answer, context)
        elif use_provider:
            judge = {
                "score": None,
                "faithfulness_score": None,
                "relevance_score": None,
                "reason": "LLM judge is not configured; no provider request was made.",
                "method": "not_configured",
            }
        else:
            judge = {
                "score": None,
                "faithfulness_score": None,
                "relevance_score": None,
                "reason": "LLM judging was skipped because paid-provider opt-in was not supplied.",
                "method": "not_run",
            }
        judge_methods.append(judge["method"])
        if judge.get("faithfulness_score") is not None:
            judge_faithfulness.append(judge["faithfulness_score"])
        if judge.get("relevance_score") is not None:
            judge_relevance.append(judge["relevance_score"])

        rows.append({
            "question": item["question"],
            "answer": answer,
            "dataset_version": dataset_version,
            "keyword_precision": round(p, 4) if p is not None else None,
            "keyword_recall": round(r, 4) if r is not None else None,
            "keyword_f1": round(f, 4) if f is not None else None,
            "answer_entity_precision": round(ep, 4) if ep is not None else None,
            "answer_entity_recall": round(er, 4) if er is not None else None,
            "answer_entity_f1": round(ef, 4) if ef is not None else None,
            "extraction_entity_precision": (
                round(extraction_entity_p, 4) if extraction_entity_p is not None else None
            ),
            "extraction_entity_recall": (
                round(extraction_entity_r, 4) if extraction_entity_r is not None else None
            ),
            "extraction_entity_f1": (
                round(extraction_entity_f, 4) if extraction_entity_f is not None else None
            ),
            "relationship_precision": round(relationship_p, 4) if relationship_p is not None else None,
            "relationship_recall": round(relationship_r, 4) if relationship_r is not None else None,
            "relationship_f1": round(relationship_f, 4) if relationship_f is not None else None,
            "exact_match": exact,
            "retrieval_k": top_k,
            "retrieval_relevance_level": relevance_level,
            "retrieval_precision_at_k": round(rp, 4) if rp is not None else None,
            "retrieval_recall_at_k": round(rr, 4) if rr is not None else None,
            "mrr": round(mrr, 4) if mrr is not None else None,
            "semantic_similarity": round(similarity, 4) if similarity is not None else None,
            "faithfulness_token_overlap_heuristic": round(faithfulness_overlap, 4),
            "answer_relevance_token_overlap_heuristic": round(relevance_overlap, 4),
            "llm_judge": judge,
            "extraction": extraction_result,
            "retrieved_chunks": len(retrieved),
            "retrieved_sources": [
                {
                    "chunk_id": chunk.get("id"),
                    "document_id": chunk.get("document_id"),
                    "filename": chunk.get("filename"),
                    "chunk_index": chunk.get("chunk_index"),
                    "score": chunk.get("score"),
                    "evidence_preview": str(chunk.get("text", ""))[:500],
                }
                for chunk in retrieved
            ],
            "generation_mode": generation_mode,
        })

    judge_status = (
        "calculated" if judge_faithfulness or judge_relevance
        else "not_run" if not use_provider
        else "not_configured" if not provider_configured
        else "unavailable"
    )
    if retriever.model is None:
        semantic_status = "not_configured"
    elif semantic_labeled_answers == 0:
        semantic_status = "no_labeled_answers"
    elif not semantic_similarities:
        semantic_status = "no_generated_answers"
    elif len(semantic_similarities) < semantic_labeled_answers:
        semantic_status = "partially_calculated"
    else:
        semantic_status = "calculated"

    processed_extractions = [
        status for status in extraction_statuses
        if status.startswith("heuristic") or status.endswith("_structured")
    ]
    if not extraction_statuses:
        extraction_status = "not_requested"
    elif not processed_extractions:
        extraction_status = "no_source_context"
    elif len(processed_extractions) < len(extraction_statuses):
        extraction_status = "partially_calculated"
    elif "not_labeled" in extraction_label_statuses and "labeled" in extraction_label_statuses:
        extraction_status = "partially_calculated"
    elif "not_labeled" in extraction_label_statuses:
        extraction_status = "not_labeled"
    else:
        extraction_status = "calculated"
    judge_method = (
        "LLM judging was skipped because paid-provider opt-in was not supplied."
        if not use_provider
        else "LLM judge unavailable because the selected provider is not configured."
        if not provider_configured
        else "Advisory 1-5 faithfulness and relevance rubric; excluded from exact/retrieval aggregates."
    )
    entity_precision_mean = _mean(answer_entity_precision)
    entity_recall_mean = _mean(answer_entity_recall)
    entity_f1_mean = _mean(answer_entity_f1)
    metrics = {
        "examples": len(rows),
        "dataset_version": dataset_version,
        "precision": _mean(keyword_precision),
        "recall": _mean(keyword_recall),
        "f1": _mean(keyword_f1),
        "keyword_precision": _mean(keyword_precision),
        "keyword_recall": _mean(keyword_recall),
        "keyword_f1": _mean(keyword_f1),
        "entity_precision": entity_precision_mean,
        "entity_recall": entity_recall_mean,
        "entity_f1": entity_f1_mean,
        "answer_entity_precision": entity_precision_mean,
        "answer_entity_recall": entity_recall_mean,
        "answer_entity_f1": entity_f1_mean,
        "extraction_entity_precision": _mean(extraction_entity_precision),
        "extraction_entity_recall": _mean(extraction_entity_recall),
        "extraction_entity_f1": _mean(extraction_entity_f1),
        "relationship_precision": _mean(relationship_precision),
        "relationship_recall": _mean(relationship_recall),
        "relationship_f1": _mean(relationship_f1),
        "exact_match": _mean(exact_matches),
        "retrieval_precision_at_k": _mean(retrieval_precision),
        "retrieval_recall_at_k": _mean(retrieval_recall),
        "mrr": _mean(reciprocal_ranks),
        "retrieval_precision_at_5": _mean(retrieval_precision_at_5),
        "semantic_similarity": _mean(semantic_similarities),
        "semantic_similarity_method": "Cosine similarity of SentenceTransformer all-MiniLM-L6-v2 embeddings; only calculated when the configured retrieval model is loaded.",
        "faithfulness_token_overlap_heuristic": _mean(lexical_faithfulness),
        "answer_relevance_token_overlap_heuristic": _mean(lexical_relevance),
        "llm_judge_faithfulness": _mean(judge_faithfulness),
        "llm_judge_relevance": _mean(judge_relevance),
        "provider_execution": {
            "opted_in": use_provider,
            "provider_configured": provider_configured,
            "answer_generation_modes": sorted(set(generation_modes)),
            "structured_extraction_statuses": sorted(set(provider_extraction_statuses))
            if provider_extraction_statuses else ["not_requested"],
            "llm_judge_status": judge_status,
        },
        "methodology": (
            "Keyword and answer-entity scores use exact set overlap after tokenization or "
            "the regex extractor; these are lexical heuristics, not semantic correctness. "
            "Extraction entity keys are normalized (name, type) pairs; "
            "relationship keys are normalized (source, relation, target) triples. Retrieval "
            "P@K uses relevant chunk IDs when labeled, otherwise de-duplicated relevant "
            "document IDs; Precision@K divides by K, Recall@K divides by all labeled "
            "relevant IDs, and MRR uses the "
            "first relevant rank. Exact match is normalized whole-answer equality."
        ),
        "metric_categories": {
            "exact_keyword_matching": {
                "status": "calculated" if keyword_precision else "not_labeled",
                "method": "Token-set intersection against expected keywords; lexical only.",
            },
            "answer_entity_matching": {
                "status": "calculated" if answer_entity_precision else "not_labeled",
                "method": "Regex entities found in the answer compared with expected entity strings.",
            },
            "extraction": {
                "status": extraction_status,
                "method": "Exact normalized entity (name,type) and relationship (source,relation,target) set metrics against explicit extraction labels.",
            },
            "retrieval_metrics": {
                "status": "calculated" if retrieval_precision else "not_labeled",
                "method": "P@K, Recall@K, and MRR against labeled chunk IDs or document IDs.",
            },
            "exact_match": {
                "status": "calculated" if exact_matches else "not_labeled",
                "method": "Normalized complete answer string equality; not paraphrase correctness.",
            },
            "semantic_similarity": {
                "status": semantic_status,
                "method": "SentenceTransformer cosine similarity; null when the embedding model is unavailable, no expected answers are labeled, or a generated answer is empty.",
            },
            "faithfulness_and_answer_relevance": {
                "status": judge_status,
                "method": judge_method,
            },
            "llm_as_a_judge": {
                "status": judge_status,
                "method": judge_method,
            },
            "human_reviewed_ground_truth": {
                "status": "separate",
                "method": "HumanEvaluation records are stored separately and are not merged into automatic metrics.",
            },
            "lexical_overlap": {
                "status": "calculated",
                "method": "Faithfulness and answer relevance token-overlap ratios; not semantic scores.",
            },
        },
        "calibration_note": "No calibrated probability or labeled outcome is supplied; calibration metrics are not calculated.",
        "extraction_statuses": sorted(set(extraction_statuses)),
        "judge_statuses": sorted(set(judge_methods)),
    }
    return {"metrics": metrics, "results": rows}


def load_versioned_dataset(path: str | Path) -> dict[str, Any]:
    dataset_path = Path(path)
    if dataset_path.stat().st_size > MAX_GOLDEN_DATASET_BYTES:
        raise ValueError("Golden dataset exceeds the maximum serialized size.")
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    validated = VersionedGoldenDataset.model_validate(payload)
    return validated.model_dump(mode="json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the versioned InsureGraph evaluation dataset.")
    parser.add_argument(
        "--dataset",
        default=str(Path(__file__).parents[1] / "data" / "samples" / "golden_dataset.json"),
        help="Path to a versioned golden dataset JSON file.",
    )
    parser.add_argument(
        "--allow-provider",
        action="store_true",
        help="Allow configured OpenAI extraction, answer generation, and judge calls.",
    )
    args = parser.parse_args()
    dataset = load_versioned_dataset(args.dataset)
    result = run_evaluation(dataset, use_provider=args.allow_provider)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
