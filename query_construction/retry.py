"""Guarded retry loop for generated queries."""

import logging
from collections.abc import Callable
from typing import TypeVar

from contracts import QueryResult

logger = logging.getLogger(__name__)
T = TypeVar("T")


def run(
    question: str,
    generate: Callable[[str], str],
    correct: Callable[[str, str], str],
    guard: Callable[[str], str | None],
    execute: Callable[[str], T],
    *,
    max_retries: int = 2,
    query_label: str = "query",
) -> QueryResult[T]:
    """Generate, guard, execute, and retry a query."""
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")

    query = generate(question)

    for attempt in range(max_retries + 1):
        logger.debug("Generated %s: %s", query_label, query)

        safety_error = guard(query)
        if safety_error:
            logger.warning("Generated %s was refused", query_label)
            return QueryResult(
                query=query,
                refusal_reason=safety_error,
                attempts=attempt + 1,
            )

        try:
            result = execute(query)
        except Exception as exc:
            if attempt == max_retries:
                raise
            logger.info(
                "%s failed; correcting attempt %d/%d",
                query_label,
                attempt + 1,
                max_retries,
            )
            query = correct(query, str(exc))
            continue

        return QueryResult(query=query, value=result, attempts=attempt + 1)

    raise RuntimeError("Unreachable query retry state")
