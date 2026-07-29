"""Deterministic answer evaluation."""

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field

from data_sources.contracts import EvaluationExample
from evaluation.contracts import GenerationMetrics
from rag_types.structured import invoke_structured

class GenerationJudgeOutput(BaseModel):
    """Structured scores returned by the optional RAG evaluation judge."""

    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevance: float = Field(ge=0.0, le=1.0)
    answer_correctness: float = Field(ge=0.0, le=1.0)


def evaluate_generation(
    prediction: str,
    example: EvaluationExample,
    *,
    benchmark: str | None = None,
    context: Sequence[str] = (),
    judge: Any = None,
) -> GenerationMetrics:
    faithfulness = None
    answer_relevance = None
    answer_correctness = None
    if judge is not None:
        context_text = "\n\n--- RETRIEVED CHUNK ---\n\n".join(context)
        judged = invoke_structured(
            judge,
            GenerationJudgeOutput,
            _judge_prompt(
                question=example.question,
                answer=prediction,
                context=context_text,
                reference_answers=example.answers,
            ),
        )
        faithfulness = float(_judge_value(judged, "faithfulness"))
        answer_relevance = float(_judge_value(judged, "answer_relevance"))
        answer_correctness = float(_judge_value(judged, "answer_correctness"))
    return GenerationMetrics(
        faithfulness=faithfulness,
        answer_relevance=answer_relevance,
        answer_correctness=answer_correctness,
    )


def _judge_value(result: Any, field_name: str) -> float:
    value = result.get(field_name) if isinstance(result, dict) else getattr(result, field_name)
    if not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"Generation judge returned invalid {field_name}")
    return float(value)


def _judge_prompt(
    *, question: str, answer: str, context: str, reference_answers: Sequence[str]
) -> str:
    return f"""Evaluate a RAG answer using the retrieved context below.

Return three scores between 0 and 1:
- faithfulness: the proportion of answer claims supported or reasonably implied by the retrieved context.
- answer_relevance: how directly, completely, and concisely the answer addresses the question.
- answer_correctness: whether the answer conveys the same correct answer as the reference answer, allowing explanatory text, paraphrasing, and equivalent dates or numbers.

Faithfulness is about support, not whether the context itself is correct. Answer relevance is about responsiveness, not whether the answer is supported. Answer correctness is about agreement with the reference answer, not whether every answer claim is supported by context.
Decompose the answer into claims internally before assigning faithfulness. Use 0 when the answer is blank or unsupported, and 1 only for fully supported/relevant answers.

Question:
{question}

Answer:
{answer}

Reference answer(s):
{" | ".join(reference_answers)}

Retrieved context:
{context}
"""
