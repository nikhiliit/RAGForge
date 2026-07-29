"""Evaluation result contracts."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RankingMetrics:
    hit_at_k: float
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float


@dataclass(frozen=True)
class RetrievalMetrics:
    document: RankingMetrics
    page: RankingMetrics | None
    evidence_text: RankingMetrics | None
    retrieved_count: int
    joint_document_hit_at_k: float = 0.0
    context_precision: float | None = None
    context_recall: float | None = None


@dataclass(frozen=True)
class RetrievalEvaluation:
    initial: RetrievalMetrics
    combined: RetrievalMetrics


@dataclass(frozen=True)
class GenerationMetrics:
    faithfulness: float | None = None
    answer_relevance: float | None = None
    answer_correctness: float | None = None
