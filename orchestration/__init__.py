"""Composable RAG orchestration."""

from orchestration.contracts import (
    PipelineConfig,
    PipelineRunResult,
    QueryStrategy,
    SearchMethod,
)
from orchestration.matrix import BASIC_RAG, build_pipeline_matrix, build_retrieval_matrix

__all__ = [
    "BASIC_RAG",
    "PipelineConfig",
    "PipelineRunResult",
    "QueryStrategy",
    "SearchMethod",
    "build_pipeline_matrix",
    "build_retrieval_matrix",
]
