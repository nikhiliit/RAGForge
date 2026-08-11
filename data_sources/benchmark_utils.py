"""Shared helpers for text-backed benchmark adapters."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def document_filename(document_id: str) -> str:
    readable = _SAFE_NAME.sub("_", document_id).strip("._")[:80] or "document"
    suffix = hashlib.sha256(document_id.encode("utf-8")).hexdigest()[:12]
    return f"{readable}_{suffix}.txt"


def document_text(title: str, body: str) -> str:
    title = title.strip()
    body = body.strip()
    return f"{title}\n\n{body}\n" if title else f"{body}\n"


def write_document(directory: Path, document_id: str, content: str) -> bool:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / document_filename(document_id)
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return False
    path.write_text(content, encoding="utf-8")
    return True


def json_lines(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            yield value


def json_array(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"{path} must contain a JSON array of objects")
    return value
