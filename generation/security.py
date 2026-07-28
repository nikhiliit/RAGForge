"""Shared sanitization for every path that exposes retrieved evidence."""

import re

_SECRET_PATTERNS = (
    re.compile(r"\b(?:sk|rk)-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(
        r"(?i)\b(?:api[_ -]?key|access[_ -]?token|client[_ -]?secret)"
        r"\s*[:=]\s*[\"']?[A-Za-z0-9_./+=-]{8,}"
    ),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
)


def redact_secrets(value: str) -> str:
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub("[REDACTED_SECRET]", value)
    return value
