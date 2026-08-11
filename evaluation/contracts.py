"""Evaluation result contracts."""

from dataclasses import dataclass
from typing import Literal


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
    claim_count: int = 0
    supported_claim_count: int = 0
    contradicted_claim_count: int = 0
    unsupported_claim_count: int = 0
    citation_validity: float | None = None
    citation_precision: float | None = None
    citation_coverage: float | None = None
    semantic_context_precision: float | None = None
    semantic_context_recall: float | None = None
    context_utilisation: float | None = None
    context_utilisation_verdict: str | None = None
    evaluation_complete: bool | None = None
    gate_passed: bool | None = None
    gate_failures: tuple[str, ...] = ()
    claim_audit: tuple["ClaimAudit", ...] = ()


@dataclass(frozen=True)
class ClaimAudit:
    claim_id: str
    text: str
    verdict: Literal["supported", "contradicted", "not_enough_evidence"]
    evidence_chunk_ids: tuple[str, ...] = ()
    cited_chunk_ids: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Deterministic task metrics shared by all benchmark layers."""

    exact_match: float | None = None
    token_f1: float | None = None
    alias_accuracy: float | None = None
    answerability_accuracy: float | None = None
    numeric_accuracy: float | None = None
    program_exact_match: float | None = None
    program_execution_accuracy: float | None = None
    evidence_path_accuracy: float | None = None
    ndcg_at_10: float | None = None
    map_at_10: float | None = None
    recall_at_10: float | None = None
    precision_at_10: float | None = None
    mrr_at_10: float | None = None
    joint_score: float | None = None
