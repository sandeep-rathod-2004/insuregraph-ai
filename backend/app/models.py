import json
import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


InsuranceEntityType = Literal[
    "POLICY",
    "INSURED_PARTY",
    "INSURER",
    "COVERAGE",
    "PREMIUM",
    "DEDUCTIBLE",
    "CLAIM",
    "INCIDENT",
    "EXCLUSION",
    "DATE",
    "MONEY",
    "EMAIL",
    "ORGANIZATION",
    "PERSON",
    "ID",
    "OTHER",
]

MAX_GOLDEN_DATASET_BYTES = 16 * 1024 * 1024
DatasetLabel = Annotated[str, Field(min_length=1, max_length=512)]


class ExpectedExtractedEntity(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=512)
    type: InsuranceEntityType


class ExpectedRelationship(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source: str = Field(min_length=1, max_length=512)
    relation: str = Field(min_length=1, max_length=80)
    target: str = Field(min_length=1, max_length=512)


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    document_ids: list[str] | None = Field(default=None, max_length=100)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=36)
    answer_mode: Literal["auto", "documents", "general"] = "auto"
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    max_context_chars: int | None = Field(default=None, ge=500, le=50000)


class ChatConversationCreate(BaseModel):
    title: str = Field(default="New chat", min_length=1, max_length=120)

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("A conversation title is required.")
        return normalized


class ChatConversationRename(BaseModel):
    title: str = Field(min_length=1, max_length=120)

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("A conversation title is required.")
        return normalized


class GraphQuery(BaseModel):
    entity: str = Field(min_length=1, max_length=512)
    depth: int = Field(default=2, ge=1, le=5)
    algorithm: str = "bfs"
    target: str | None = None


class EvaluationExample(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=2, max_length=4000)
    expected_answer: str = Field(default="", max_length=20000)
    expected_keywords: list[DatasetLabel] = Field(default_factory=list, max_length=100)
    expected_entities: list[DatasetLabel] = Field(default_factory=list, max_length=100)
    expected_extracted_entities: list[ExpectedExtractedEntity] = Field(default_factory=list, max_length=100)
    expected_relationships: list[ExpectedRelationship] = Field(default_factory=list, max_length=100)
    relevant_document_ids: list[DatasetLabel] = Field(default_factory=list, max_length=100)
    relevant_chunk_ids: list[DatasetLabel] = Field(default_factory=list, max_length=500)
    extraction_text: str | None = Field(default=None, max_length=100000)
    evaluate_extraction: bool = False
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)

    @field_validator("relevant_document_ids", "relevant_chunk_ids")
    @classmethod
    def reject_duplicate_references(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("Relevance references must be unique.")
        return value


class EvaluationChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1, max_length=512)
    document_id: str = Field(min_length=1, max_length=512)
    filename: str = Field(default="golden-source.txt", max_length=512)
    chunk_index: int = Field(default=0, ge=0, le=1000000)
    text: str = Field(min_length=1, max_length=24000)
    owner_id: str | None = Field(default=None, max_length=36, exclude=True)


class VersionedGoldenDataset(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    dataset_id: str = Field(
        min_length=1,
        max_length=120,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$",
    )
    version: str = Field(min_length=1, max_length=120)
    schema_version: int = Field(strict=True, ge=1, le=1)
    chunks: list[EvaluationChunk] = Field(default_factory=list, max_length=500)
    examples: list[EvaluationExample] = Field(min_length=1, max_length=100)

    @classmethod
    def validate_dataset_parts(
        cls,
        chunks: list[EvaluationChunk],
        examples: list[EvaluationExample],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not examples:
            raise ValueError("Golden dataset must contain at least one example.")
        if len(examples) > 100:
            raise ValueError("Golden dataset cannot contain more than 100 examples.")
        if len(chunks) > 500:
            raise ValueError("Golden dataset cannot contain more than 500 chunks.")

        chunk_ids = [chunk.id for chunk in chunks]
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Chunk IDs must be unique within a dataset.")

        available_chunk_ids = set(chunk_ids)
        available_document_ids = {chunk.document_id for chunk in chunks}
        for index, example in enumerate(examples):
            relevant_chunk_ids = set(example.relevant_chunk_ids)
            unknown_chunks = relevant_chunk_ids - available_chunk_ids
            if unknown_chunks:
                raise ValueError(
                    f"examples[{index}] references chunk IDs not present in the dataset."
                )
            unknown_documents = set(example.relevant_document_ids) - available_document_ids
            if unknown_documents:
                raise ValueError(
                    f"examples[{index}] references document IDs not present in the dataset."
                )
            if example.relevant_chunk_ids and example.relevant_document_ids:
                relevant_documents = set(example.relevant_document_ids)
                chunk_documents = {
                    chunk.document_id
                    for chunk in chunks
                    if chunk.id in relevant_chunk_ids
                }
                if not chunk_documents.issubset(relevant_documents):
                    raise ValueError(
                        f"examples[{index}] has relevant chunk IDs outside its relevant documents."
                    )

        payload = dict(metadata or {})
        payload["chunks"] = [chunk.model_dump(mode="json") for chunk in chunks]
        payload["examples"] = [example.model_dump(mode="json") for example in examples]
        serialized = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if len(serialized.encode("utf-8")) > MAX_GOLDEN_DATASET_BYTES:
            raise ValueError("Golden dataset exceeds the maximum serialized size.")

    @model_validator(mode="after")
    def validate_references_and_size(self):
        self.validate_dataset_parts(
            self.chunks,
            self.examples,
            {
                "dataset_id": self.dataset_id,
                "version": self.version,
                "schema_version": self.schema_version,
            },
        )
        return self


class EvaluationRequest(BaseModel):
    dataset: list[EvaluationExample] = Field(min_length=1, max_length=100)
    dataset_version: str = Field(default="unversioned", min_length=1, max_length=120)
    chunks: list[EvaluationChunk] | None = Field(default=None, max_length=500)

    @model_validator(mode="before")
    @classmethod
    def reject_mixed_dataset_formats(cls, value):
        if isinstance(value, dict) and "dataset" in value:
            versioned_fields = {"dataset_id", "version", "schema_version", "examples"}
            if versioned_fields.intersection(value):
                raise ValueError("Do not mix legacy and versioned dataset request fields.")
        return value


class GoldenDatasetCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=120)


class GoldenDatasetUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=120)


class GoldenDatasetVersionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    version: str = Field(min_length=1, max_length=120)
    schema_version: int = Field(strict=True, ge=1, le=1)
    chunk_ids: list[str] = Field(default_factory=list, max_length=500)
    examples: list[EvaluationExample] = Field(min_length=1, max_length=100)

    @field_validator("chunk_ids")
    @classmethod
    def reject_duplicate_chunk_ids(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("Chunk IDs must be unique within a dataset version.")
        return value


class WorkflowRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)


class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=12, max_length=256)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", normalized):
            raise ValueError("A valid email address is required.")
        return normalized


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=256)


class UserPreferences(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_answer_mode: Literal["auto", "documents", "general"] = "auto"
    default_top_k: int = Field(default=5, ge=1, le=20)
    default_min_score: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)


class UserSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str | None = Field(default=None, min_length=3, max_length=320)
    preferences: UserPreferences | None = None

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", normalized):
            raise ValueError("A valid email address is required.")
        return normalized


class HumanEvaluationRequest(BaseModel):
    evaluation_run_id: str | None = None
    answer_id: str | None = None
    relevance: int = Field(ge=1, le=5)
    faithfulness: int = Field(ge=1, le=5)
    comments: str = Field(default="", max_length=5000)


class GoldenExampleInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=2, max_length=4000)
    expected_answer: str = Field(default="", max_length=20000)
    expected_keywords: list[str] = Field(default_factory=list)
    expected_entities: list[str] = Field(default_factory=list)
    expected_extracted_entities: list[ExpectedExtractedEntity] = Field(default_factory=list)
    expected_relationships: list[ExpectedRelationship] = Field(default_factory=list)
    relevant_document_ids: list[str] = Field(default_factory=list)
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    extraction_text: str | None = Field(default=None, max_length=100000)
    evaluate_extraction: bool = False
    dataset_version: str = Field(default="unversioned", min_length=1, max_length=120)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)


class ExtractedEntity(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=512)
    type: InsuranceEntityType
    evidence_quote: str = Field(min_length=1, max_length=2000)


class ExtractedRelationship(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source: str = Field(min_length=1, max_length=512)
    relation: str = Field(min_length=1, max_length=80)
    target: str = Field(min_length=1, max_length=512)
    evidence_quote: str = Field(min_length=1, max_length=2000)


class ExtractedRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    summary_quote: str = Field(min_length=1, max_length=2000)
    entities: list[ExtractedEntity] = Field(default_factory=list, max_length=200)
    relationships: list[ExtractedRelationship] = Field(default_factory=list, max_length=200)
