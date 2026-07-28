"""Shared document construction."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document

from exceptions import IngestionError


@dataclass(frozen=True)
class DocumentKind:
    content_type: str
    modality: str
    artifact_kind: str
    representation: str


def create_document(
    text: str,
    kind: DocumentKind,
    metadata: Mapping[str, Any],
) -> Document:
    """Create a non-empty document with normalized metadata."""
    content = text.strip()
    if not content:
        raise IngestionError("Cannot create an empty document")
    return Document(
        page_content=content,
        metadata={
            "content_type": kind.content_type,
            "modality": kind.modality,
            "artifact_kind": kind.artifact_kind,
            "representation": kind.representation,
            **metadata,
        },
    )
