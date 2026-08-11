"""Runner result contracts."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from evaluation.contracts import BenchmarkMetrics, GenerationMetrics, RetrievalEvaluation
from orchestration.contracts import PipelineConfig, PipelineRunResult


@dataclass(frozen=True)
class EvaluatedRun:
    dataset_id: str
    dataset_version: str
    config: PipelineConfig
    run: PipelineRunResult
    retrieval: RetrievalEvaluation
    generation: GenerationMetrics
    benchmark: BenchmarkMetrics = field(default_factory=BenchmarkMetrics)
    provenance: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AblationSummary:
    dataset_id: str
    scheduled_runs: int
    skipped_runs: int
    completed_runs: int
    failed_runs: int = 0
