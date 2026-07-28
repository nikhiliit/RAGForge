"""Shared public contracts."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, Mapping, Protocol, TypeVar, TypedDict

if TYPE_CHECKING:
    from langchain_core.documents import Document
else:
    Document = Any

T = TypeVar("T")


class Retriever(Protocol):
    def invoke(self, query: str) -> list[Document]: ...


class ChunkMetadata(TypedDict, total=False):
    document_id: str
    source_id: str
    parent_source_id: str | None
    document_key: str
    source: str
    source_name: str
    source_extension: str
    mime_type: str
    chunk_index: int
    relevance_score: float


@dataclass(frozen=True)
class GenerationResult:
    question: str
    answer: str
    additional_retrieval_calls: int = 0
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None
    metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class IngestionResult:
    source_id: str
    document_key: str
    stored_ids: tuple[str, ...]
    attachment_results: tuple["IngestionResult", ...] = ()


@dataclass(frozen=True)
class PreparedIngestion:
    source_id: str
    document_key: str
    documents: tuple[Document, ...]
    attachments: tuple[Any, ...] = ()
    attachment_root: Any | None = None


@dataclass(frozen=True)
class QueryResult(Generic[T]):
    query: str
    value: T | None = None
    refusal_reason: str | None = None
    attempts: int = 1

    @property
    def refused(self) -> bool:
        return self.refusal_reason is not None

    @property
    def legacy_value(self) -> T | str | None:
        if self.refusal_reason:
            return f"Refused: {self.refusal_reason}."
        return self.value

    def __iter__(self):
        yield self.query
        yield self.legacy_value
