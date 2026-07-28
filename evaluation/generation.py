"""Deterministic answer evaluation."""

import re
from collections import Counter

from data_sources.contracts import EvaluationExample
from evaluation.contracts import GenerationMetrics

_TOKEN_PATTERN = re.compile(r"\w+")
_NUMBER_PATTERN = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?%?")


def _normalize(value: str) -> str:
    return " ".join(_TOKEN_PATTERN.findall(value.casefold()))


def _token_f1(prediction: str, reference: str) -> float:
    predicted = Counter(_TOKEN_PATTERN.findall(prediction.casefold()))
    expected = Counter(_TOKEN_PATTERN.findall(reference.casefold()))
    overlap = sum((predicted & expected).values())
    if not predicted or not expected or not overlap:
        return 0.0
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(expected.values())
    return 2 * precision * recall / (precision + recall)


def _numbers(value: str) -> tuple[float, ...]:
    values = []
    for match in _NUMBER_PATTERN.findall(value):
        is_percent = match.endswith("%")
        number = float(match.rstrip("%").replace(",", ""))
        values.append(number / 100 if is_percent else number)
    return tuple(values)


def evaluate_generation(
    prediction: str,
    example: EvaluationExample,
    *,
    numeric_tolerance: float = 1e-4,
) -> GenerationMetrics:
    references = example.answers
    exact_match = max(
        (_normalize(prediction) == _normalize(reference) for reference in references),
        default=False,
    )
    token_f1 = max(
        (_token_f1(prediction, reference) for reference in references),
        default=0.0,
    )
    numeric_match = None
    if example.answer_type == "numeric":
        predicted_numbers = _numbers(prediction)
        numeric_match = float(
            any(
                abs(predicted - expected)
                <= numeric_tolerance * max(1.0, abs(expected))
                for reference in references
                for predicted in predicted_numbers
                for expected in _numbers(reference)
            )
        )
    return GenerationMetrics(
        exact_match=float(exact_match),
        token_f1=token_f1,
        numeric_match=numeric_match,
        answered=bool(prediction.strip()),
    )
