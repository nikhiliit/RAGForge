"""Fail-closed release gates for generation evaluation."""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class GenerationGatePolicy:
    faithfulness: float = 0.9
    answer_relevance: float = 0.8
    citation_validity: float = 1.0
    citation_coverage: float = 0.8
    semantic_context_recall: float = 0.8

    def thresholds(self) -> Mapping[str, float]:
        return {
            "faithfulness": self.faithfulness,
            "answer_relevance": self.answer_relevance,
            "citation_validity": self.citation_validity,
            "citation_coverage": self.citation_coverage,
            "semantic_context_recall": self.semantic_context_recall,
        }


def evaluate_gate(
    values: Mapping[str, float],
    policy: GenerationGatePolicy | None = None,
    *,
    context_utilisation_present: bool,
) -> tuple[str, ...]:
    policy = policy or GenerationGatePolicy()
    failures = tuple(
        f"{name}<{minimum:g}"
        for name, minimum in policy.thresholds().items()
        if values.get(name, 0.0) < minimum
    )
    if not context_utilisation_present:
        failures += ("context_utilisation_missing",)
    return failures
