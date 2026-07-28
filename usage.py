"""Per-run model, embedding, and reranker accounting."""

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from threading import Lock
from typing import Any, TypeVar

from langchain_core.embeddings import Embeddings

from contracts import GenerationResult, UsageMetrics
from exceptions import ConfigurationError

T = TypeVar("T")
_CURRENT_COUNTER: ContextVar["UsageCounter | None"] = ContextVar(
    "ragforge_usage_counter",
    default=None,
)


def _message_usage(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage_metadata", None) or {}
    return (
        int(usage.get("input_tokens", 0) or 0),
        int(usage.get("output_tokens", 0) or 0),
    )


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float | None:
    """Price a token count from the RAG_*_COST_PER_1M_TOKENS settings, if set."""
    input_rate = os.getenv("RAG_INPUT_COST_PER_1M_TOKENS")
    output_rate = os.getenv("RAG_OUTPUT_COST_PER_1M_TOKENS")
    if input_rate is None or output_rate is None:
        return None
    try:
        return (input_tokens * float(input_rate) + output_tokens * float(output_rate)) / 1_000_000
    except ValueError as exc:
        raise ConfigurationError(
            "RAG_INPUT_COST_PER_1M_TOKENS and RAG_OUTPUT_COST_PER_1M_TOKENS must be numbers"
        ) from exc


class UsageCounter:
    """Thread-safe mutable accumulator whose public snapshot is immutable."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._model_calls = 0
        self._embedding_calls = 0
        self._embedded_texts = 0
        self._reranker_calls = 0
        self._input_tokens = 0
        self._output_tokens = 0

    def record_model_response(self, response: Any) -> None:
        input_tokens, output_tokens = _message_usage(response)
        with self._lock:
            self._model_calls += 1
            self._input_tokens += input_tokens
            self._output_tokens += output_tokens

    def record_embedding(self, texts: int) -> None:
        with self._lock:
            self._embedding_calls += 1
            self._embedded_texts += texts

    def record_reranker(self) -> None:
        with self._lock:
            self._reranker_calls += 1

    def record_generation(self, result: GenerationResult) -> None:
        with self._lock:
            self._model_calls += result.model_calls
            self._input_tokens += result.input_tokens
            self._output_tokens += result.output_tokens

    def snapshot(self) -> UsageMetrics:
        with self._lock:
            estimated_cost = estimate_cost_usd(self._input_tokens, self._output_tokens)
            return UsageMetrics(
                model_calls=self._model_calls,
                embedding_calls=self._embedding_calls,
                embedded_texts=self._embedded_texts,
                reranker_calls=self._reranker_calls,
                input_tokens=self._input_tokens,
                output_tokens=self._output_tokens,
                estimated_cost_usd=estimated_cost,
            )


@contextmanager
def track_usage(counter: UsageCounter) -> Iterator[None]:
    token = _CURRENT_COUNTER.set(counter)
    try:
        yield
    finally:
        _CURRENT_COUNTER.reset(token)


def record_model_response(response: Any) -> None:
    counter = _CURRENT_COUNTER.get()
    if counter is not None:
        counter.record_model_response(response)


def record_embedding(texts: int) -> None:
    counter = _CURRENT_COUNTER.get()
    if counter is not None:
        counter.record_embedding(texts)


def record_reranker() -> None:
    counter = _CURRENT_COUNTER.get()
    if counter is not None:
        counter.record_reranker()


def context_callable(operation: Callable[[], T]) -> Callable[[], T]:
    """Capture the current usage context for execution in another thread."""
    context = copy_context()
    return lambda: context.run(operation)


class UsageTrackingEmbeddings(Embeddings):
    """Transparent embedding adapter that records calls and batch sizes."""

    def __init__(self, delegate: Any) -> None:
        self.delegate = delegate

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        record_embedding(len(texts))
        return self.delegate.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        record_embedding(1)
        return self.delegate.embed_query(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.delegate, name)
