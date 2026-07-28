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


@dataclass(frozen=True)
class RetrievalEvaluation:
    initial: RetrievalMetrics
    combined: RetrievalMetrics


@dataclass(frozen=True)
class GenerationMetrics:
    exact_match: float
    token_f1: float
    numeric_match: float | None
    answered: bool
    abstained: bool = False
    abstention_correct: float = 0.0
    answerability_accuracy: float = 0.0
    benchmark: str = "generic"
