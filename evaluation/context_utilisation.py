"""Controlled paired and counterfactual context-utilisation protocols."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from prompt_router import PromptRouteContext, resolve_prompt
from rag_types.structured import invoke_structured


@dataclass(frozen=True)
class CounterfactualCase:
    case_id: str
    question: str
    original_context: str
    counterfactual_context: str


@dataclass(frozen=True)
class CounterfactualResult:
    case_id: str
    original_answer: str
    counterfactual_answer: str
    score: float
    verdict: str
    reason: str


class CounterfactualJudgeOutput(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    verdict: str
    reason: str


def _get(result: Any, field: str) -> Any:
    return result.get(field) if isinstance(result, Mapping) else getattr(result, field)


def run_counterfactual_suite(
    cases: Sequence[CounterfactualCase],
    generate: Callable[[str, str], str],
    judge: Any,
    *,
    dataset_id: str = "counterfactual",
) -> tuple[CounterfactualResult, ...]:
    """Run isolated synthetic cases without mutating an indexed corpus."""
    route = resolve_prompt(
        "counterfactual_utilisation",
        PromptRouteContext(dataset_id=dataset_id),
    )
    results = []
    for case in cases:
        original_answer = generate(case.question, case.original_context)
        counterfactual_answer = generate(case.question, case.counterfactual_context)
        prompt = f"SYSTEM\n{route.spec.system_template}\n\nUSER\n" + route.spec.render_user(
            question=case.question,
            counterfactual=case.counterfactual_context,
            answer=original_answer,
            counterfactual_answer=counterfactual_answer,
        )
        judged = invoke_structured(judge, CounterfactualJudgeOutput, prompt)
        results.append(
            CounterfactualResult(
                case_id=case.case_id,
                original_answer=original_answer,
                counterfactual_answer=counterfactual_answer,
                score=float(_get(judged, "score")),
                verdict=str(_get(judged, "verdict")),
                reason=str(_get(judged, "reason")),
            )
        )
    return tuple(results)
