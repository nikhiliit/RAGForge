"""Shared public contracts."""

from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypedDict, TypeVar

if TYPE_CHECKING:
    from langchain_core.documents import Document
else:
    Document = Any

T = TypeVar("T")


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return FrozenMapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, FrozenMapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_thaw(item) for item in value)
    if isinstance(value, frozenset):
        return {_thaw(item) for item in value}
    return deepcopy(value)


class FrozenMapping(Mapping[str, Any]):
    """An immutable metadata snapshot that remains compatible with ``asdict``."""

    def __init__(self, values: Mapping[str, Any]) -> None:
        self._values = {str(key): _freeze(value) for key, value in values.items()}

    def __getitem__(self, key: str) -> Any:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        return {key: _thaw(value) for key, value in self._values.items()}

    def __repr__(self) -> str:
        return f"FrozenMapping({self._values!r})"


class IngestionStatus(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"


@dataclass(frozen=True)
class AttachmentFailure:
    attachment: str
    exception_type: str
    message: str


class Retriever(Protocol):
    # Positional-only so LangChain retrievers (whose parameter is named
    # "input") satisfy the protocol structurally.
    def invoke(self, query: str, /) -> list[Document]: ...


class InvokableModel(Protocol):
    """The minimal model surface needed by unstructured generation calls."""

    def invoke(self, input: Any, /) -> Any: ...


class LanguageModel(InvokableModel, Protocol):
    """An invokable model that can return schema-validated output."""

    def with_structured_output(
        self,
        schema: Any,
        /,
        **kwargs: Any,
    ) -> InvokableModel: ...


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
    tenant_id: str
    source_sha256: str
    chunk_id: str
    page_number: int
    sheet_name: str
    section: str
    category_depth: int
    content_type: str
    modality: str
    artifact_kind: str
    representation: str
    chunk_overlap_chars: int
    chunk_max_characters: int
    chunking_strategy: str
    refinement_fallback: str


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

    def __post_init__(self) -> None:
        if not self.question.strip():
            raise ValueError("GenerationResult requires a non-blank question")
        if not isinstance(self.answer, str):
            raise TypeError("GenerationResult answer must be a string")
        for field_name in (
            "additional_retrieval_calls",
            "model_calls",
            "input_tokens",
            "output_tokens",
        ):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be >= 0")
        if self.estimated_cost_usd is not None and self.estimated_cost_usd < 0:
            raise ValueError("estimated_cost_usd must be >= 0")
        if self.metadata is not None:
            object.__setattr__(self, "metadata", FrozenMapping(self.metadata))


@dataclass(frozen=True)
class UsageMetrics:
    model_calls: int = 0
    embedding_calls: int = 0
    embedded_texts: int = 0
    reranker_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "model_calls",
            "embedding_calls",
            "embedded_texts",
            "reranker_calls",
            "input_tokens",
            "output_tokens",
        ):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be >= 0")
        if self.estimated_cost_usd is not None and self.estimated_cost_usd < 0:
            raise ValueError("estimated_cost_usd must be >= 0")


@dataclass(frozen=True)
class IngestionResult:
    source_id: str
    document_key: str
    stored_ids: tuple[str, ...]
    attachment_results: tuple["IngestionResult", ...] = ()
    status: IngestionStatus = IngestionStatus.COMPLETE
    attachment_failures: tuple[AttachmentFailure, ...] = ()

    def __post_init__(self) -> None:
        if not self.source_id.strip() or not self.document_key.strip():
            raise ValueError("IngestionResult requires source_id and document_key")
        object.__setattr__(self, "stored_ids", tuple(self.stored_ids))
        object.__setattr__(self, "attachment_results", tuple(self.attachment_results))
        object.__setattr__(self, "attachment_failures", tuple(self.attachment_failures))
        status = IngestionStatus(self.status)
        object.__setattr__(self, "status", status)
        incomplete_children = any(
            result.status is IngestionStatus.PARTIAL for result in self.attachment_results
        )
        if status is IngestionStatus.COMPLETE and (
            self.attachment_failures or incomplete_children
        ):
            raise ValueError(
                "Complete ingestion cannot contain attachment failures or partial children"
            )

    @property
    def all_stored_ids(self) -> tuple[str, ...]:
        return (
            *self.stored_ids,
            *(
                stored_id
                for result in self.attachment_results
                for stored_id in result.all_stored_ids
            ),
        )


@dataclass(frozen=True)
class PreparedIngestion:
    source_id: str
    document_key: str
    documents: tuple[Document, ...]
    attachments: tuple[Path, ...] = ()
    attachment_root: Path | None = None

    def __post_init__(self) -> None:
        if not self.source_id.strip() or not self.document_key.strip():
            raise ValueError("PreparedIngestion requires source_id and document_key")
        object.__setattr__(self, "documents", tuple(self.documents))
        object.__setattr__(self, "attachments", tuple(self.attachments))


@dataclass(frozen=True)
class QueryResult(Generic[T]):
    query: str
    value: T | None = None
    refusal_reason: str | None = None
    attempts: int = 1

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise ValueError("QueryResult requires a non-blank query")
        if self.attempts < 1:
            raise ValueError("attempts must be >= 1")
        if self.refusal_reason is not None:
            if not self.refusal_reason.strip():
                raise ValueError("refusal_reason cannot be blank")
            if self.value is not None:
                raise ValueError("A refused query cannot also contain a value")

    @property
    def refused(self) -> bool:
        return self.refusal_reason is not None
