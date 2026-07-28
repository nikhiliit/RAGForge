"""Durable storage for visual and structured artifacts derived at ingestion.

PGVector stores searchable text and lightweight references.  The bytes needed
to render a chart, frame, or table live here instead of in vector metadata.
"""

import hashlib
from pathlib import Path

from settings import IngestionSettings

# Deprecated compatibility value. Runtime code reads IngestionSettings.
ARTIFACT_STORE = Path("data/artifacts")



def _artifact_id(source_id, artifact_kind, content_sha256):
    value = f"{source_id}:{artifact_kind}:{content_sha256}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def store_binary_artifact(content, source_id, artifact_kind, suffix, mime_type):
    """Persist bytes once and return JSON-safe metadata for a retrieval record."""
    if not source_id:
        raise ValueError("source_id is required to store an artifact")
    if not suffix.startswith("."):
        suffix = f".{suffix}"

    content_sha256 = hashlib.sha256(content).hexdigest()
    artifact_id = _artifact_id(source_id, artifact_kind, content_sha256)
    artifact_store = IngestionSettings.from_env().artifact_store
    destination = artifact_store / source_id / artifact_kind / f"{artifact_id}{suffix.lower()}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        destination.write_bytes(content)

    return {
        "artifact_id": artifact_id,
        "artifact_uri": str(destination),
        "artifact_sha256": content_sha256,
        "artifact_mime_type": mime_type,
    }


def store_text_artifact(content, source_id, artifact_kind, suffix=".html", mime_type="text/html"):
    """Persist a structured text artifact, such as extracted table HTML."""
    return store_binary_artifact(
        content.encode("utf-8"), source_id, artifact_kind, suffix, mime_type
    )


def source_artifact_reference(path, source_id, mime_type):
    """Reference an original source that is already preserved in the raw store."""
    path = Path(path)
    return {
        "artifact_id": _artifact_id(source_id, "source", source_id),
        "artifact_uri": str(path),
        "artifact_sha256": source_id,
        "artifact_mime_type": mime_type,
    }
