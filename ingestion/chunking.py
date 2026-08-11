"""Basic Unstructured title-based chunking.

Each ``Title`` starts a new logical section. Unlike the previous pipeline,
there is no semantic re-splitting, LLM summarisation, or separate docstore:
the resulting chunk text is embedded and stored directly in PGVector.
"""

import hashlib
import logging
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from unstructured.chunking.title import chunk_by_title

from ingestion.builders.text import split_text_content
from settings import IngestionSettings

logger = logging.getLogger(__name__)


@dataclass
class _ExtractedChunk:
    text: str
    metadata: Any


def create_chunks(elements, *, embedding_model=None, settings=None):
    """Create basic section-aware chunks using Unstructured's defaults."""
    settings = settings or IngestionSettings.from_env()
    overlap = settings.chunk_overlap_chars
    max_characters = settings.chunk_max_characters
    chunks = chunk_by_title(
        elements,
        max_characters=max_characters,
        new_after_n_chars=max(1, int(max_characters * 0.8)),
        combine_text_under_n_chars=max(1, min(500, int(max_characters * 0.2))),
        overlap=overlap,
        overlap_all=overlap > 0,
    )
    if settings.chunking_strategy in {"recursive", "semantic"}:
        split_chunks = []
        for chunk in chunks:
            content = (getattr(chunk, "text", "") or "").strip()
            for text in split_text_content(
                content,
                settings=settings,
                embedding_model=embedding_model,
            ):
                split_chunks.append(
                    _ExtractedChunk(text=text, metadata=getattr(chunk, "metadata", None))
                )
        chunks = split_chunks
    logger.debug("Chunked %d elements into %d chunks", len(elements), len(chunks))
    return chunks


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_metadata(source):
    path = Path(source).expanduser().resolve()
    mime_type, _ = mimetypes.guess_type(path.name)
    return {
        "source": str(path),
        "source_name": path.name,
        "source_extension": path.suffix.lower(),
        "source_sha256": _sha256_file(path),
        "mime_type": mime_type or "application/octet-stream",
    }


def _copy_chunk_metadata(chunk):
    """Keep only scalar metadata that PGVector can serialise safely."""
    raw_metadata = getattr(chunk, "metadata", None)
    metadata = {}
    for field in ("page_number", "sheet_name", "section", "category_depth"):
        value = getattr(raw_metadata, field, None)
        if value is not None:
            metadata[field] = value
    return metadata


def chunks_to_documents(chunks, source, *, settings=None, **extra_metadata):
    """Convert non-empty Unstructured chunks into searchable documents.

    Every vector retains the source identity and the chunk's available page,
    sheet, or section metadata, so results can later be cited and re-ingested.
    """
    source_metadata = _source_metadata(source)
    settings = settings or IngestionSettings.from_env()
    overlap = settings.chunk_overlap_chars
    documents = []
    for chunk_index, chunk in enumerate(chunks):
        content = (getattr(chunk, "text", "") or "").strip()
        if not content:
            continue

        metadata = {
            "modality": "text",
            "artifact_kind": "text_chunk",
            "representation": "raw_text",
            "chunk_overlap_chars": overlap,
            "chunk_max_characters": settings.chunk_max_characters,
            "chunking_strategy": settings.chunking_strategy,
            **source_metadata,
            **_copy_chunk_metadata(chunk),
            **extra_metadata,
            "chunk_index": chunk_index,
        }

        documents.append(Document(page_content=content, metadata=metadata))

    logger.debug("Prepared %d non-empty documents", len(documents))
    return documents
