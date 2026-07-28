"""Reciprocal-rank fusion for document lists."""

from collections import defaultdict


def document_key(document):
    """Return a stable identity for cross-list deduplication."""
    metadata = document.metadata
    source = metadata.get("source_sha256") or metadata.get("source_id") or metadata.get("source")
    chunk_index = metadata.get("chunk_index")
    if source is not None and chunk_index is not None:
        return (source, chunk_index)
    return document.page_content


def reciprocal_rank_fusion(results, k=60):
    """Fuse ranked lists into one deduplicated ranking."""
    fused_scores = defaultdict(float)
    doc_map = {}

    for documents in results:
        for rank, document in enumerate(documents, start=1):
            key = document_key(document)
            doc_map[key] = document
            fused_scores[key] += 1 / (k + rank)

    ordered_keys = sorted(fused_scores, key=lambda key: fused_scores[key], reverse=True)
    return [doc_map[key] for key in ordered_keys]
