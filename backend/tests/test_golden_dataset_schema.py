import json
import sys

import pytest
from pydantic import ValidationError

from app import evaluation, models
from app.evaluation import load_versioned_dataset
from app.models import EvaluationChunk, VersionedGoldenDataset


def valid_dataset():
    return {
        "dataset_id": "claims-regression",
        "version": "1.0.0",
        "schema_version": 1,
        "chunks": [{
            "id": "chunk-1",
            "document_id": "document-1",
            "filename": "claims.txt",
            "chunk_index": 0,
            "text": "Claim CLM-1 is active.",
        }],
        "examples": [{
            "question": "What is the claim status?",
            "expected_keywords": ["active"],
            "expected_entities": ["CLM-1"],
            "expected_extracted_entities": [{"name": "CLM-1", "type": "CLAIM"}],
            "expected_relationships": [{
                "source": "CLM-1",
                "relation": "LINKED_TO",
                "target": "POL-1",
            }],
            "relevant_document_ids": ["document-1"],
            "relevant_chunk_ids": ["chunk-1"],
        }],
    }


def test_versioned_dataset_schema_is_shared_with_cli(tmp_path):
    payload = valid_dataset()
    parsed = VersionedGoldenDataset.model_validate(payload)
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert load_versioned_dataset(path) == parsed.model_dump(mode="json")


def test_empty_chunks_are_valid_when_examples_have_no_references():
    payload = valid_dataset()
    payload["chunks"] = []
    payload["examples"][0]["relevant_document_ids"] = []
    payload["examples"][0]["relevant_chunk_ids"] = []

    validated = VersionedGoldenDataset.model_validate(payload)

    assert validated.chunks == []


def test_matching_document_and_chunk_references_are_valid():
    assert VersionedGoldenDataset.model_validate(valid_dataset())


@pytest.mark.parametrize(
    "document_ids,chunk_ids",
    [
        (["document-1"], []),
        ([], ["chunk-1"]),
    ],
)
def test_document_or_chunk_references_can_be_supplied_independently(document_ids, chunk_ids):
    payload = valid_dataset()
    payload["examples"][0]["relevant_document_ids"] = document_ids
    payload["examples"][0]["relevant_chunk_ids"] = chunk_ids

    assert VersionedGoldenDataset.model_validate(payload)


def test_conflicting_document_and_chunk_references_are_rejected():
    payload = valid_dataset()
    payload["chunks"].append({
        "id": "chunk-2",
        "document_id": "document-2",
        "text": "Claim CLM-2 is closed.",
    })
    payload["examples"][0]["relevant_document_ids"] = ["document-2"]

    with pytest.raises(ValidationError, match="outside its relevant documents"):
        VersionedGoldenDataset.model_validate(payload)


@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset_id", ""),
        ("dataset_id", "not a valid id"),
        ("version", " "),
        ("schema_version", 2),
        ("schema_version", True),
        ("schema_version", "1"),
    ],
)
def test_versioned_dataset_rejects_invalid_metadata(field, value):
    payload = valid_dataset()
    payload[field] = value

    with pytest.raises(ValidationError):
        VersionedGoldenDataset.model_validate(payload)


def test_versioned_dataset_rejects_missing_example_fields():
    payload = valid_dataset()
    del payload["examples"][0]["question"]

    with pytest.raises(ValidationError):
        VersionedGoldenDataset.model_validate(payload)


@pytest.mark.parametrize(
    "example_field,value",
    [
        ("expected_extracted_entities", [{"name": "CLM-1", "type": "INVALID"}]),
        ("expected_relationships", [{"source": "CLM-1", "relation": "LINKED_TO"}]),
    ],
)
def test_versioned_dataset_validates_nested_extraction_labels(example_field, value):
    payload = valid_dataset()
    payload["examples"][0][example_field] = value

    with pytest.raises(ValidationError):
        VersionedGoldenDataset.model_validate(payload)


def test_versioned_dataset_rejects_duplicate_chunk_ids():
    payload = valid_dataset()
    payload["chunks"].append({**payload["chunks"][0], "document_id": "document-2"})

    with pytest.raises(ValidationError, match="Chunk IDs must be unique"):
        VersionedGoldenDataset.model_validate(payload)


@pytest.mark.parametrize(
    "field,value",
    [
        ("relevant_document_ids", ["missing-document"]),
        ("relevant_chunk_ids", ["missing-chunk"]),
    ],
)
def test_versioned_dataset_rejects_invalid_internal_references(field, value):
    payload = valid_dataset()
    payload["examples"][0][field] = value

    with pytest.raises(ValidationError, match="references"):
        VersionedGoldenDataset.model_validate(payload)


def test_versioned_dataset_rejects_oversized_fields_and_collections():
    payload = valid_dataset()
    payload["chunks"][0]["text"] = "x" * 24001
    with pytest.raises(ValidationError):
        VersionedGoldenDataset.model_validate(payload)

    payload = valid_dataset()
    payload["examples"] = payload["examples"] * 101
    with pytest.raises(ValidationError):
        VersionedGoldenDataset.model_validate(payload)


def test_cli_rejects_oversized_files_before_json_parsing(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "MAX_GOLDEN_DATASET_BYTES", 8)
    path = tmp_path / "oversized.json"
    path.write_text(" " * 9, encoding="utf-8")

    with pytest.raises(ValueError, match="maximum serialized size"):
        load_versioned_dataset(path)


@pytest.mark.parametrize(
    ("extra_args", "expected_provider_opt_in"),
    [
        ([], False),
        (["--allow-provider"], True),
    ],
)
def test_cli_provider_usage_requires_explicit_flag(
    monkeypatch, capsys, extra_args, expected_provider_opt_in
):
    calls = []
    monkeypatch.setattr(
        evaluation,
        "load_versioned_dataset",
        lambda _path: {"dataset_id": "cli-test", "version": "1.0.0"},
    )
    monkeypatch.setattr(
        evaluation,
        "run_evaluation",
        lambda _dataset, use_provider: calls.append(use_provider) or {"metrics": {}},
    )
    monkeypatch.setattr(sys, "argv", ["insuregraph-evaluate", *extra_args])

    evaluation.main()

    assert calls == [expected_provider_opt_in]
    capsys.readouterr()


def test_client_chunk_owner_id_is_excluded_from_normalized_data():
    chunk = EvaluationChunk.model_validate({
        **valid_dataset()["chunks"][0],
        "owner_id": "client-selected-owner",
    })

    assert "owner_id" not in chunk.model_dump()


def test_versioned_dataset_rejects_aggregate_size_over_limit(monkeypatch):
    monkeypatch.setattr(models, "MAX_GOLDEN_DATASET_BYTES", 100)

    with pytest.raises(ValidationError, match="maximum serialized size"):
        VersionedGoldenDataset.model_validate(valid_dataset())
