"""Optional document boundaries for retrieval and generation.

Scopes are deliberately explicit.  A normal RAG question remains global
unless its caller supplies a scope.
"""

from dataclasses import dataclass

from ingestion.identity import document_key_for_identity


@dataclass(frozen=True)
class RetrievalScope:
    """Restrict one request to chunks from exactly one logical document."""

    document_key: str
    display_name: str
    tenant_id: str | None = None

    def __post_init__(self):
        if not self.document_key:
            raise ValueError("RetrievalScope requires a document_key")
        if not self.display_name:
            raise ValueError("RetrievalScope requires a display_name")
        if self.tenant_id is not None and not self.tenant_id.strip():
            raise ValueError("tenant_id cannot be blank")

    @classmethod
    def for_document_id(cls, document_id, display_name=None, *, tenant_id=None):
        return cls(
            document_key=document_key_for_identity(document_id),
            display_name=display_name or str(document_id),
            tenant_id=tenant_id,
        )

    @property
    def metadata_filter(self):
        """Exact PGVector JSONB filter shared by vector and BM25 retrieval."""
        metadata = {"document_key": self.document_key}
        if self.tenant_id is not None:
            metadata["tenant_id"] = self.tenant_id
        return metadata

    def as_dict(self):
        return {
            "document_key": self.document_key,
            "display_name": self.display_name,
            "tenant_id": self.tenant_id,
        }


def document_aware_question(question, scope=None):
    """Add deterministic document context before query transformation.

    This is not an LLM rewrite: it cannot invent facts, costs no additional
    call, and is applied only when a caller explicitly supplies a scope.
    """
    if scope is None:
        return question
    return (
        f"Selected document: {scope.display_name}\n"
        "Answer only about this selected document.\n\n"
        f"Question: {question}"
    )
