"""Shared retry policy and structured failure classification."""

import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar

import httpx

from exceptions import ConfigurationError

T = TypeVar("T")


class FailureCategory(StrEnum):
    CONFIGURATION = "configuration"
    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    AUTHENTICATION = "authentication"
    NETWORK = "network"
    DATA = "data"
    SAFETY = "safety"
    EXTERNAL_SERVICE = "external_service"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    INTERNAL = "internal"


@dataclass(frozen=True)
class Failure:
    category: FailureCategory
    stage: str
    exception_type: str
    message: str
    retryable: bool = False


def classify_failure(exc: Exception, *, stage: str) -> Failure:
    name = type(exc).__name__
    message = str(exc)
    lowered_name = name.casefold()
    lowered = message.casefold()
    # Exception-type evidence is checked before message sniffing: a message is
    # free text and "429" may be part of a row count, so bare substring checks
    # would misroute deterministic data errors into the retry queue.
    if (
        isinstance(exc, ConfigurationError)
        or "configuration" in lowered_name
        or "environment" in lowered_name
    ):
        category, retryable = FailureCategory.CONFIGURATION, False
    elif isinstance(exc, TimeoutError | httpx.TimeoutException):
        category, retryable = FailureCategory.TIMEOUT, True
    elif isinstance(exc, httpx.NetworkError):
        category, retryable = FailureCategory.NETWORK, True
    elif isinstance(exc, httpx.HTTPStatusError):
        category = FailureCategory.EXTERNAL_SERVICE
        retryable = exc.response.status_code in {408, 429, 500, 502, 503, 504}
    elif "ratelimit" in lowered_name:
        category, retryable = FailureCategory.RATE_LIMIT, True
    elif "authentication" in lowered_name or "permissiondenied" in lowered_name:
        category, retryable = FailureCategory.AUTHENTICATION, False
    elif isinstance(exc, ValueError | FileNotFoundError | UnicodeError):
        category, retryable = FailureCategory.DATA, False
    elif (
        "outofmemory" in lowered_name
        or "resourceexhausted" in lowered_name
        or "cuda out of memory" in lowered
    ):
        category, retryable = FailureCategory.RESOURCE_EXHAUSTED, True
    elif re.search(r"\brate.?limit(ed|s)?\b|\b429\b", lowered):
        category, retryable = FailureCategory.RATE_LIMIT, True
    elif re.search(r"\b40[13]\b|\bauthenticat|\bunauthorized\b", lowered):
        category, retryable = FailureCategory.AUTHENTICATION, False
    else:
        category, retryable = FailureCategory.INTERNAL, False
    return Failure(category, stage, name, message, retryable)


def retry_call(
    operation: Callable[[], T],
    *,
    attempts: int,
    backoff_seconds: float,
    retryable: Callable[[Exception], bool],
) -> T:
    """Run an operation with bounded exponential backoff and jitter."""
    if attempts < 1:
        raise ValueError("attempts must be at least one")
    for attempt in range(attempts):
        try:
            return operation()
        except Exception as exc:
            if attempt + 1 == attempts or not retryable(exc):
                raise
            delay = backoff_seconds * (2**attempt)
            time.sleep(delay + random.uniform(0, max(0.001, delay * 0.1)))
    raise RuntimeError("unreachable retry state")
