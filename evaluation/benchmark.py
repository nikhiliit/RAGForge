"""Deterministic benchmark scoring and task-layer registry."""

import json
import math
import re
import string
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

from data_sources.contracts import (
    BenchmarkLayer,
    BenchmarkSpec,
    EvaluationExample,
)
from evaluation.contracts import BenchmarkMetrics
from orchestration.contracts import PipelineRunResult

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_WHITESPACE = re.compile(r"\s+")
_NUMBER = re.compile(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)")
_OPERATION = re.compile(r"^\s*([A-Za-z_]+)\((.*)\)\s*$")
_REFUSAL_PREFIXES = (
    "i don't have an answer",
    "i do not have an answer",
    "no answer",
    "not enough information",
)
_SCALES = {
    "thousand": 1_000.0,
    "million": 1_000_000.0,
    "billion": 1_000_000_000.0,
    "percent": 0.01,
    "%": 0.01,
}

BENCHMARK_SPECS: dict[str, BenchmarkSpec] = {
    "beir-scifact": BenchmarkSpec(
        BenchmarkLayer.RETRIEVAL,
        primary_metric="ndcg_at_10",
        retrieval_only=True,
    ),
    "kilt-nq": BenchmarkSpec(
        BenchmarkLayer.SINGLE_HOP,
        primary_metric="joint_score",
    ),
    "2wikimultihopqa": BenchmarkSpec(
        BenchmarkLayer.MULTI_HOP,
        primary_metric="joint_score",
    ),
    "finqa": BenchmarkSpec(
        BenchmarkLayer.NUMERICAL,
        primary_metric="numeric_accuracy",
    ),
}


def benchmark_spec(dataset_id: str) -> BenchmarkSpec:
    """Return benchmark behavior, defaulting legacy QA to single-hop scoring."""
    return BENCHMARK_SPECS.get(
        dataset_id,
        BenchmarkSpec(BenchmarkLayer.SINGLE_HOP, primary_metric="joint_score"),
    )


def generation_evaluation_required(dataset_id: str) -> bool:
    """Whether an official benchmark run requires the semantic protocol."""
    spec = BENCHMARK_SPECS.get(dataset_id)
    return spec is not None and not spec.retrieval_only


def normalize_answer(value: str) -> str:
    """Apply the standard extractive-QA normalization policy."""
    lowered = value.casefold()
    without_punctuation = "".join(
        character for character in lowered if character not in string.punctuation
    )
    without_articles = _ARTICLES.sub(" ", without_punctuation)
    return _WHITESPACE.sub(" ", without_articles).strip()


def _structured_payload(prediction: str) -> dict[str, Any]:
    stripped = prediction.strip()
    if not stripped.startswith("{"):
        return {}
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def extract_answer(prediction: str) -> str:
    """Extract the benchmark answer from structured JSON or return raw text."""
    payload = _structured_payload(prediction)
    answer = payload.get("answer")
    return str(answer) if answer is not None else prediction.strip()


def is_abstention(prediction: str) -> bool:
    payload = _structured_payload(prediction)
    if payload.get("abstained") is True:
        return True
    normalized = prediction.strip().casefold()
    return any(normalized.startswith(prefix) for prefix in _REFUSAL_PREFIXES)


def exact_match(prediction: str, answers: Sequence[str]) -> float:
    normalized = normalize_answer(extract_answer(prediction))
    return float(any(normalized == normalize_answer(answer) for answer in answers))


def token_f1(prediction: str, answers: Sequence[str]) -> float:
    predicted = normalize_answer(extract_answer(prediction)).split()
    if not answers:
        return float(not predicted)

    def score(reference: str) -> float:
        expected = normalize_answer(reference).split()
        overlap = sum((Counter(predicted) & Counter(expected)).values())
        if not predicted or not expected:
            return float(predicted == expected)
        if not overlap:
            return 0.0
        precision = overlap / len(predicted)
        recall = overlap / len(expected)
        return 2 * precision * recall / (precision + recall)

    return max(score(answer) for answer in answers)


def alias_accuracy(prediction: str, answers: Sequence[str]) -> float:
    """Score an exact match against any normalized answer alias."""
    if is_abstention(prediction):
        return 0.0
    predicted = normalize_answer(extract_answer(prediction))
    return float(any(predicted == normalize_answer(answer) for answer in answers))


def _numeric_value(value: str, *, unit: str | None, scale: float | None) -> float | None:
    normalized = value.casefold()
    match = _NUMBER.search(normalized)
    if not match:
        return None
    number = float(match.group(0).replace(",", ""))
    detected_scale = next(
        (factor for label, factor in _SCALES.items() if label in normalized),
        1.0,
    )
    if scale is not None:
        detected_scale = float(scale)
    elif unit and unit.casefold() in _SCALES and unit.casefold() not in normalized:
        detected_scale = _SCALES[unit.casefold()]
    return number * detected_scale


def numeric_accuracy(
    prediction: str,
    answers: Sequence[str],
    *,
    unit: str | None = None,
    scale: float | None = None,
    absolute_tolerance: float = 1e-4,
    relative_tolerance: float = 1e-3,
) -> float:
    predicted = _numeric_value(extract_answer(prediction), unit=unit, scale=scale)
    if predicted is None:
        return 0.0
    expected_values = (_numeric_value(answer, unit=unit, scale=scale) for answer in answers)
    return float(
        any(
            expected is not None
            and math.isclose(
                predicted,
                expected,
                abs_tol=absolute_tolerance,
                rel_tol=relative_tolerance,
            )
            for expected in expected_values
        )
    )


def _predicted_program(prediction: str) -> tuple[str, ...]:
    program = _structured_payload(prediction).get("program", ())
    if isinstance(program, str):
        return (program.strip(),)
    if isinstance(program, list):
        return tuple(str(step).strip() for step in program)
    return ()


def execute_program(program: Sequence[str]) -> float | bool | None:
    """Execute the small, allow-listed arithmetic language used by FinQA."""
    results: list[float | bool] = []

    def operand(raw: str) -> float | bool:
        value = raw.strip()
        if value.startswith("#"):
            index = int(value[1:])
            return results[index]
        if value.casefold().startswith("const_"):
            value = value[6:]
        return float(value.replace(",", "").replace("%", ""))

    operations = {
        "add": lambda left, right: float(left) + float(right),
        "subtract": lambda left, right: float(left) - float(right),
        "multiply": lambda left, right: float(left) * float(right),
        "divide": lambda left, right: float(left) / float(right),
        "exp": lambda left, right: float(left) ** float(right),
        "greater": lambda left, right: float(left) > float(right),
    }
    try:
        for step in program:
            match = _OPERATION.match(step)
            if not match or match.group(1).casefold() not in operations:
                return None
            arguments = [item.strip() for item in match.group(2).split(",")]
            if len(arguments) != 2:
                return None
            operation = operations[match.group(1).casefold()]
            results.append(operation(operand(arguments[0]), operand(arguments[1])))
    except (IndexError, ValueError, ZeroDivisionError, OverflowError):
        return None
    return results[-1] if results else None


def _program_execution_accuracy(
    prediction: str,
    example: EvaluationExample,
) -> float | None:
    predicted_program = _predicted_program(prediction)
    if not predicted_program:
        return 0.0 if example.program else None
    result = execute_program(predicted_program)
    if result is None:
        return 0.0
    expected = example.attributes.get("execution_answer")
    if expected is None:
        return None
    expected_value = _numeric_value(str(expected), unit=None, scale=None)
    if expected_value is None or isinstance(result, bool):
        expected_boolean = str(expected).casefold() in {"true", "yes", "1"}
        return float(isinstance(result, bool) and result == expected_boolean)
    return float(
        math.isclose(
            float(result),
            expected_value,
            abs_tol=1e-4,
            rel_tol=1e-3,
        )
    )


def _evidence_path_accuracy(
    result: PipelineRunResult | None,
    expected_documents: Sequence[str],
) -> float | None:
    if result is None or not expected_documents:
        return None
    retrieved = (
        document.document_id
        for trace in (result.initial_retrieval, *result.active_rounds)
        for document in trace.documents
    )
    seen: list[str] = []
    for document_id in retrieved:
        if document_id not in seen:
            seen.append(document_id)
    positions = []
    for document_id in expected_documents:
        try:
            positions.append(seen.index(document_id))
        except ValueError:
            return 0.0
    return float(positions == sorted(positions))


def evaluate_benchmark(
    prediction: str,
    example: EvaluationExample,
    *,
    result: PipelineRunResult | None = None,
) -> BenchmarkMetrics:
    """Evaluate a prediction without any model-based judge."""
    abstained = is_abstention(prediction)
    answerability = float(
        (not example.answerable and abstained) or (example.answerable and not abstained)
    )
    em = exact_match(prediction, example.answers) if example.answerable else float(abstained)
    f1 = token_f1(prediction, example.answers) if example.answerable else float(abstained)
    alias = alias_accuracy(prediction, example.answers) if example.answerable else float(abstained)
    numeric = (
        numeric_accuracy(
            prediction,
            example.answers,
            unit=example.expected_unit,
            scale=example.expected_scale,
        )
        if example.answer_type == "numeric"
        else None
    )
    predicted_program = _predicted_program(prediction)
    normalized_prediction = tuple(normalize_answer(step) for step in predicted_program)
    expected_program = tuple(normalize_answer(step) for step in example.program)
    program_exact = float(normalized_prediction == expected_program) if expected_program else None
    program_execution = _program_execution_accuracy(prediction, example)
    path_accuracy = _evidence_path_accuracy(result, example.document_ids)
    answer_score = numeric if numeric is not None else alias
    evidence_score = path_accuracy if path_accuracy is not None else 1.0
    return BenchmarkMetrics(
        exact_match=em,
        token_f1=f1,
        alias_accuracy=alias,
        answerability_accuracy=answerability,
        numeric_accuracy=numeric,
        program_exact_match=program_exact,
        program_execution_accuracy=program_execution,
        evidence_path_accuracy=path_accuracy,
        joint_score=answer_score * evidence_score,
    )


def ranked_retrieval_metrics(
    ranked_document_ids: Iterable[str],
    relevance: dict[str, int],
    *,
    k: int = 10,
) -> BenchmarkMetrics:
    """Compute deterministic BEIR-style metrics for one ranked result list."""
    ranked = list(ranked_document_ids)[:k]
    gains = [max(0, int(relevance.get(document_id, 0))) for document_id in ranked]
    relevant = {document_id for document_id, score in relevance.items() if score > 0}
    hits = [index for index, document_id in enumerate(ranked, start=1) if document_id in relevant]
    dcg = sum((2**gain - 1) / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))
    ideal = sorted((score for score in relevance.values() if score > 0), reverse=True)[:k]
    idcg = sum((2**gain - 1) / math.log2(rank + 1) for rank, gain in enumerate(ideal, start=1))
    precisions = [
        sum(1 for document_id in ranked[:rank] if document_id in relevant) / rank for rank in hits
    ]
    denominator = min(len(relevant), k)
    return BenchmarkMetrics(
        ndcg_at_10=dcg / idcg if idcg else 0.0,
        map_at_10=sum(precisions) / denominator if denominator else 0.0,
        recall_at_10=len(hits) / len(relevant) if relevant else 0.0,
        precision_at_10=len(hits) / len(ranked) if ranked else 0.0,
        mrr_at_10=1.0 / hits[0] if hits else 0.0,
    )
