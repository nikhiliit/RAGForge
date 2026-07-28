"""Deterministic answer evaluation."""

import re
import string
from collections import Counter

from data_sources.contracts import EvaluationExample
from evaluation.contracts import GenerationMetrics

_TOKEN_PATTERN = re.compile(r"\w+")
_SCALED_NUMBER_PATTERN = re.compile(
    r"([-+]?\d[\d,]*(?:\.\d+)?)\s*(%|percent|thousand|million|billion)?",
    re.IGNORECASE,
)
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_ABSTENTION_PATTERNS = (
    re.compile(r"\bi (?:do not|don't) have (?:enough )?(?:an )?answer\b", re.IGNORECASE),
    re.compile(
        r"\bi (?:do not|don't) have enough (?:information|evidence|context)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\binsufficient (?:information|evidence|context)\b", re.IGNORECASE),
    re.compile(r"\bnot enough (?:information|evidence|context)\b", re.IGNORECASE),
    re.compile(r"\bcannot (?:be )?(?:answer|determine)\b", re.IGNORECASE),
)


def _normalize(value: str, benchmark: str) -> str:
    normalized = value.casefold()
    if benchmark == "hotpotqa":
        normalized = "".join(
            character for character in normalized if character not in string.punctuation
        )
        normalized = _ARTICLES.sub(" ", normalized)
    return " ".join(_TOKEN_PATTERN.findall(normalized))


def _token_f1(prediction: str, reference: str, benchmark: str) -> float:
    predicted = Counter(_TOKEN_PATTERN.findall(_normalize(prediction, benchmark)))
    expected = Counter(_TOKEN_PATTERN.findall(_normalize(reference, benchmark)))
    overlap = sum((predicted & expected).values())
    if not predicted or not expected or not overlap:
        return 0.0
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(expected.values())
    return 2 * precision * recall / (precision + recall)


def _numbers(value: str) -> tuple[float, ...]:
    scales = {
        "thousand": 1_000.0,
        "million": 1_000_000.0,
        "billion": 1_000_000_000.0,
    }
    values = []
    for raw_number, raw_scale in _SCALED_NUMBER_PATTERN.findall(value):
        number = float(raw_number.replace(",", ""))
        scale = raw_scale.casefold()
        if scale in {"%", "percent"}:
            number /= 100
        else:
            number *= scales.get(scale, 1.0)
        values.append(number)
    return tuple(values)


def _abstained(value: str) -> bool:
    return any(pattern.search(value) for pattern in _ABSTENTION_PATTERNS)


def evaluate_generation(
    prediction: str,
    example: EvaluationExample,
    *,
    numeric_tolerance: float = 1e-4,
    benchmark: str | None = None,
) -> GenerationMetrics:
    benchmark = (benchmark or "generic").casefold()
    references = example.answers
    exact_match = max(
        (
            _normalize(prediction, benchmark) == _normalize(reference, benchmark)
            for reference in references
        ),
        default=False,
    )
    token_f1 = max(
        (_token_f1(prediction, reference, benchmark) for reference in references),
        default=0.0,
    )
    numeric_match = None
    if example.answer_type == "numeric":
        predicted_numbers = _numbers(prediction)
        numeric_match = float(
            any(
                abs(predicted - expected) <= numeric_tolerance * max(1.0, abs(expected))
                for reference in references
                for predicted in predicted_numbers
                for expected in _numbers(reference)
            )
        )
    abstained = _abstained(prediction)
    abstention_correct = float(abstained and not example.answerable)
    answerability_accuracy = float(
        (example.answerable and not abstained) or (not example.answerable and abstained)
    )
    return GenerationMetrics(
        exact_match=float(exact_match),
        token_f1=token_f1,
        numeric_match=numeric_match,
        answered=bool(prediction.strip()),
        abstained=abstained,
        abstention_correct=abstention_correct,
        answerability_accuracy=answerability_accuracy,
        benchmark=benchmark,
    )
