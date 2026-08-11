"""Retrieval and generation evaluation."""

from evaluation.benchmark import evaluate_benchmark, ranked_retrieval_metrics
from evaluation.context_utilisation import (
    CounterfactualCase,
    CounterfactualResult,
    run_counterfactual_suite,
)
from evaluation.gates import GenerationGatePolicy
from evaluation.generation import evaluate_generation
from evaluation.retrieval import evaluate_retrieval

__all__ = [
    "evaluate_benchmark",
    "evaluate_generation",
    "CounterfactualCase",
    "CounterfactualResult",
    "GenerationGatePolicy",
    "run_counterfactual_suite",
    "evaluate_retrieval",
    "ranked_retrieval_metrics",
]
