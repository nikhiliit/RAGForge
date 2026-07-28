"""Plain-text document builder."""

import math
import re
from pathlib import Path
from typing import Any

from exceptions import ConfigurationError
from ingestion.builders.common import DocumentKind, create_document
from settings import IngestionSettings

TEXT_KIND = DocumentKind("text", "text", "text_chunk", "raw_text")
MAX_CHARS = 3000
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


def _split_text(
    text: str,
    *,
    max_chars: int = MAX_CHARS,
    overlap: int = 200,
) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        maximum_end = min(start + max_chars, len(text))
        end = maximum_end
        if maximum_end < len(text):
            boundary = max(
                text.rfind("\n\n", start, maximum_end),
                text.rfind("\n", start, maximum_end),
                text.rfind(" ", start, maximum_end),
            )
            if boundary > start + max_chars // 2:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _split_recursive(
    text: str,
    *,
    max_chars: int = MAX_CHARS,
    overlap: int = 200,
) -> list[str]:
    text = text.strip()
    chunks = []
    start = 0
    separators = ("\n\n", "\n", ". ", " ")
    while start < len(text):
        maximum_end = min(start + max_chars, len(text))
        end = maximum_end
        if maximum_end < len(text):
            for separator in separators:
                boundary = text.rfind(separator, start, maximum_end)
                if boundary > start:
                    end = boundary + len(separator)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _cosine_distance(left: list[float], right: list[float]) -> float:
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    similarity = sum(a * b for a, b in zip(left, right, strict=True))
    return 1 - similarity / (left_norm * right_norm)


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _split_semantic(
    text: str,
    *,
    embedding_model: Any,
    max_chars: int,
    overlap: int,
    breakpoint_percentile: float,
    embedding_batch_size: int = 64,
) -> list[str]:
    sentences = [
        sentence.strip()
        for sentence in _SENTENCE_BOUNDARY.split(text.strip())
        if sentence.strip()
    ]
    if len(sentences) < 2:
        return _split_recursive(text, max_chars=max_chars, overlap=overlap)
    vectors = []
    for start in range(0, len(sentences), embedding_batch_size):
        vectors.extend(
            embedding_model.embed_documents(
                sentences[start : start + embedding_batch_size]
            )
        )
    if len(vectors) != len(sentences):
        raise ValueError(
            f"Embedding model returned {len(vectors)} vectors for "
            f"{len(sentences)} sentences"
        )
    distances = [
        _cosine_distance(vectors[index], vectors[index + 1])
        for index in range(len(vectors) - 1)
    ]
    if math.isclose(min(distances), max(distances)):
        return _split_recursive(text, max_chars=max_chars, overlap=overlap)
    threshold = _percentile(distances, breakpoint_percentile)
    groups = []
    current = [sentences[0]]
    for index, sentence in enumerate(sentences[1:]):
        if distances[index] > threshold:
            groups.append(" ".join(current))
            current = []
        current.append(sentence)
    groups.append(" ".join(current))
    chunks = []
    for group in groups:
        chunks.extend(
            _split_recursive(group, max_chars=max_chars, overlap=overlap)
        )
    return chunks


def text_documents(
    path: Path,
    metadata: dict[str, Any],
    *,
    settings: IngestionSettings | None = None,
    embedding_model: Any = None,
) -> list[Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    settings = settings or IngestionSettings.from_env()
    chunks = split_text_content(
        text,
        settings=settings,
        embedding_model=embedding_model,
    )
    strategy = settings.chunking_strategy
    return [
        create_document(
            chunk,
            TEXT_KIND,
            {
                **metadata,
                "chunk_index": index,
                "chunking_strategy": strategy,
                "chunk_max_characters": settings.chunk_max_characters,
                "chunk_overlap_chars": settings.chunk_overlap_chars,
            },
        )
        for index, chunk in enumerate(chunks)
    ]


def split_text_content(
    text: str,
    *,
    settings: IngestionSettings,
    embedding_model: Any = None,
) -> list[str]:
    """Apply the configured splitter to already-extracted text."""
    strategy = settings.chunking_strategy
    split_kwargs = {
        "max_chars": settings.chunk_max_characters,
        "overlap": settings.chunk_overlap_chars,
    }
    if strategy == "simple":
        chunks = _split_text(text, **split_kwargs)
    elif strategy == "recursive":
        chunks = _split_recursive(text, **split_kwargs)
    else:
        if embedding_model is None:
            raise ConfigurationError(
                "Semantic chunking requires an embedding model"
            )
        chunks = _split_semantic(
            text,
            embedding_model=embedding_model,
            **split_kwargs,
            breakpoint_percentile=settings.semantic_breakpoint_percentile,
            embedding_batch_size=settings.semantic_embedding_batch_size,
        )
    return chunks


def enforce_max_characters(
    text: str, *, settings: IngestionSettings
) -> list[str]:
    """Hard-cap structure-aware builder output without discarding its structure."""
    return _split_recursive(
        text,
        max_chars=settings.chunk_max_characters,
        overlap=settings.chunk_overlap_chars,
    )
