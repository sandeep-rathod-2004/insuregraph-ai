import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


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


class ExpectedExtractedEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=512)
    type: InsuranceEntityType


class ExpectedRelationship(BaseModel):
    model_config = ConfigDict(extra="forbid")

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
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)


class EvaluationChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=512)
    document_id: str = Field(min_length=1, max_length=512)
    filename: str = Field(default="golden-source.txt", max_length=512)
    chunk_index: int = Field(default=0, ge=0)
    text: str = Field(min_length=1, max_length=24000)
    owner_id: str | None = None


class EvaluationRequest(BaseModel):
    dataset: list[EvaluationExample] = Field(min_length=1, max_length=100)
    dataset_version: str = Field(default="unversioned", min_length=1, max_length=120)
    chunks: list[EvaluationChunk] | None = Field(default=None, max_length=500)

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
