"""Retrieval, fusion, refinement, reranking, and scope primitives."""

from importlib import import_module

__all__ = [
    "RetrievalScope",
    "document_aware_question",
    "reciprocal_rank_fusion",
    "rerank",
]

_EXPORTS = {
    "RetrievalScope": ("retrieval.scope", "RetrievalScope"),
    "document_aware_question": ("retrieval.scope", "document_aware_question"),
    "reciprocal_rank_fusion": ("retrieval.fusion", "reciprocal_rank_fusion"),
    "rerank": ("retrieval.rerank", "rerank"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module_name, attribute = _EXPORTS[name]
    return getattr(import_module(module_name), attribute)
