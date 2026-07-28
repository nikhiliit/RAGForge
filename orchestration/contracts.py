"""Orchestration contracts."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from contracts import FrozenMapping, GenerationResult, UsageMetrics


class QueryStrategy(StrEnum):
    DIRECT = "direct"
    MULTI_QUERY = "multi_query"
    HYDE = "hyde"
    DECOMPOSITION = "decomposition"
    STEP_BACK = "step_back"
    RAG_FUSION = "rag_fusion"


class SearchMethod(StrEnum):
    VECTOR = "vector"
    HYBRID = "hybrid"


class MergeMethod(StrEnum):
    SINGLE = "single"
    UNIQUE_UNION = "unique_union"
    RRF = "rrf"


@dataclass(frozen=True)
class PipelineConfig:
    query_strategy: QueryStrategy
    search_method: SearchMethod
    refine: bool
    rerank: bool
    active_retrieval: bool

    @property
    def pipeline_id(self) -> str:
        stages = [
            self.query_strategy.value,
            self.search_method.value,
            "refine" if self.refine else "no_refine",
            "rerank" if self.rerank else "no_rerank",
            "active" if self.active_retrieval else "fixed",
        ]
        return "__".join(stages)


@dataclass(frozen=True)
class QueryPlan:
    original_question: str
    retrieval_queries: tuple[str, ...]
    merge_method: MergeMethod
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "attributes", FrozenMapping(self.attributes))


@dataclass(frozen=True)
class RetrievedDocumentTrace:
    document_id: str
    chunk_id: str
    rank: int
    content: str
    page_number: int | None = None
    relevance_score: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", FrozenMapping(self.metadata))


@dataclass(frozen=True)
class RetrievalTrace:
    queries: tuple[str, ...]
    documents: tuple[RetrievedDocumentTrace, ...]
    latency_seconds: float
    round_index: int = 0


@dataclass(frozen=True)
class PipelineRunResult:
    environment_id: str
    pipeline_id: str
    example_id: str
    question: str
    generation: GenerationResult
    initial_retrieval: RetrievalTrace
    active_rounds: tuple[RetrievalTrace, ...]
    total_latency_seconds: float
    error: str | None = None
    query_latency_seconds: float = 0.0
    generation_latency_seconds: float = 0.0
    usage: UsageMetrics = field(default_factory=UsageMetrics)
