"""Shared retry policy and structured failure classification."""

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar

import httpx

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
    lowered = message.casefold()
    if "configuration" in name.casefold() or "environment" in name.casefold():
        category, retryable = FailureCategory.CONFIGURATION, False
    elif isinstance(exc, TimeoutError | httpx.TimeoutException):
        category, retryable = FailureCategory.TIMEOUT, True
    elif isinstance(exc, httpx.NetworkError):
        category, retryable = FailureCategory.NETWORK, True
    elif isinstance(exc, httpx.HTTPStatusError):
        category = FailureCategory.EXTERNAL_SERVICE
        retryable = exc.response.status_code in {408, 429, 500, 502, 503, 504}
    elif "rate limit" in lowered or "429" in lowered:
        category, retryable = FailureCategory.RATE_LIMIT, True
    elif "401" in lowered or "403" in lowered or "authentication" in lowered:
        category, retryable = FailureCategory.AUTHENTICATION, False
    elif isinstance(exc, (ValueError, FileNotFoundError, UnicodeError)):
        category, retryable = FailureCategory.DATA, False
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
