"""Stable identities used to address one logical source document.

``source_id`` identifies particular bytes.  ``document_key`` identifies the
logical document across re-ingestion, so it is the right value for a metadata
retrieval scope as well as stale-vector replacement.
"""

import hashlib
import uuid

_VECTOR_ID_NAMESPACE = uuid.UUID("2f9c9d1e-2b8f-4e3a-9d1a-8e3c1f6b4a2d")


def document_key_for_identity(identity):
    """Return the stable metadata key for a non-empty document identity."""
    if not identity:
        raise ValueError("A document identity is required")
    return hashlib.sha256(str(identity).encode("utf-8")).hexdigest()


def vector_id_for_document(document, ordinal):
    """Return the backend-independent stable id for one stored chunk."""
    document_key = document.metadata.get("document_key", "")
    source_id = (
        document.metadata.get("source_id")
        or document.metadata.get("source_sha256")
        or document.metadata.get("source", "")
    )
    return str(
        uuid.uuid5(
            _VECTOR_ID_NAMESPACE,
            f"{document_key}:{source_id}:{ordinal}",
        )
    )
