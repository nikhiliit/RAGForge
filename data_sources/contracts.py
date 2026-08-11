"""Dataset-neutral ingestion and evaluation contracts."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

JSONValue = str | int | float | bool | None
Attributes = Mapping[str, JSONValue]


class BenchmarkLayer(StrEnum):
    RETRIEVAL = "retrieval"
    SINGLE_HOP = "single_hop"
    MULTI_HOP = "multi_hop"
    NUMERICAL = "numerical"


@dataclass(frozen=True)
class BenchmarkSpec:
    layer: BenchmarkLayer
    primary_metric: str
    retrieval_only: bool = False


@dataclass(frozen=True)
class SourceDocument:
    document_id: str
    uri: str
    display_name: str
    media_type: str
    checksum: str | None = None
    attributes: Attributes = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.document_id or not self.uri:
            raise ValueError("SourceDocument requires document_id and uri")


@dataclass(frozen=True)
class EvidenceReference:
    document_id: str
    text: str | None = None
    page_number: int | None = None
    section: str | None = None
    paragraph_id: int | None = None
    sentence_id: int | None = None
    relevance: int = 1
    start_offset: int | None = None
    end_offset: int | None = None

    def __post_init__(self) -> None:
        if not self.document_id:
            raise ValueError("EvidenceReference requires document_id")
        if self.relevance < 0:
            raise ValueError("EvidenceReference relevance must be non-negative")


@dataclass(frozen=True)
class EvaluationExample:
    example_id: str
    question: str
    answers: tuple[str, ...]
    evidence: tuple[EvidenceReference, ...]
    answerable: bool
    answer_type: str | None = None
    document_ids: tuple[str, ...] = ()
    reasoning_steps: tuple[str, ...] = ()
    program: tuple[str, ...] = ()
    expected_unit: str | None = None
    expected_scale: float | None = None
    attributes: Attributes = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.example_id or not self.question:
            raise ValueError("EvaluationExample requires example_id and question")
        if self.answerable and not self.answers:
            raise ValueError("Answerable examples require at least one answer")
        object.__setattr__(self, "answers", tuple(self.answers))
        object.__setattr__(self, "evidence", tuple(self.evidence))
        object.__setattr__(self, "document_ids", tuple(self.document_ids))
        object.__setattr__(self, "reasoning_steps", tuple(self.reasoning_steps))
        object.__setattr__(self, "program", tuple(self.program))


@dataclass(frozen=True)
class DatasetManifest:
    dataset_id: str
    version: str
    documents: tuple[SourceDocument, ...]
    examples: tuple[EvaluationExample, ...]

    def __post_init__(self) -> None:
        document_ids = [document.document_id for document in self.documents]
        example_ids = [example.example_id for example in self.examples]
        if len(set(document_ids)) != len(document_ids):
            raise ValueError("Dataset contains duplicate document IDs")
        if len(set(example_ids)) != len(example_ids):
            raise ValueError("Dataset contains duplicate example IDs")
        known_documents = set(document_ids)
        referenced_documents = {
            document_id
            for example in self.examples
            for document_id in (
                *example.document_ids,
                *(item.document_id for item in example.evidence),
            )
        }
        missing_documents = referenced_documents - known_documents
        if missing_documents:
            missing = ", ".join(sorted(missing_documents))
            raise ValueError(f"Dataset references unknown documents: {missing}")


class DatasetEndpoint(Protocol):
    def load_manifest(self) -> DatasetManifest: ...
