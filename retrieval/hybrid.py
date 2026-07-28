"""Hybrid vector and BM25 retrieval."""

import json
from collections.abc import Mapping
from threading import Lock
from typing import Any

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from contracts import Retriever
from ingestion.storage.vectors import get_all_documents, get_retriever
from retrieval.fusion import reciprocal_rank_fusion

_BM25_CACHE: dict[tuple[str, str, str, str], BM25Retriever] = {}
_BM25_CACHE_LOCK = Lock()


class HybridRetriever:
    """Combine two retrievers with reciprocal-rank fusion."""

    def __init__(self, vector_retriever: Retriever, bm25_retriever: Retriever) -> None:
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever

    def invoke(self, query: str) -> list[Document]:
        vector_results = self.vector_retriever.invoke(query)
        bm25_results = self.bm25_retriever.invoke(query)
        return reciprocal_rank_fusion([vector_results, bm25_results])


def get_hybrid_retriever(
    collection_name: str = "rag_docs",
    k: int = 4,
    metadata_filter: Mapping[str, Any] | None = None,
    embedding_model: Any = None,
    vector_backend: str | None = None,
    persist_directory: str | None = None,
    profile: Any = None,
) -> HybridRetriever:
    """Build a hybrid retriever for one collection."""
    backend_kwargs: dict[str, Any] = {}
    if vector_backend or persist_directory or profile:
        backend_kwargs = {
            "embedding_model": embedding_model,
            "vector_backend": vector_backend,
            "persist_directory": persist_directory,
            "profile": profile,
        }
    vector_retriever = get_retriever(
        collection_name, k=k, metadata_filter=metadata_filter, **backend_kwargs
    )
    all_documents_kwargs = {
        key: value for key, value in backend_kwargs.items() if key != "embedding_model"
    }
    cache_key = (
        collection_name,
        json.dumps(metadata_filter or {}, sort_keys=True, default=str),
        str(vector_backend or getattr(profile, "vector_backend", profile)),
        str(persist_directory or getattr(profile, "chroma_persist_directory", "")),
    )
    with _BM25_CACHE_LOCK:
        bm25_retriever = _BM25_CACHE.get(cache_key)
    if bm25_retriever is None:
        documents = get_all_documents(
            collection_name, metadata_filter=metadata_filter, **all_documents_kwargs
        )
        if not documents:
            raise ValueError(
                f"Cannot build hybrid retriever for empty collection '{collection_name}'"
            )
        bm25_retriever = BM25Retriever.from_documents(documents)
        with _BM25_CACHE_LOCK:
            bm25_retriever = _BM25_CACHE.setdefault(cache_key, bm25_retriever)
    bm25_retriever.k = k
    return HybridRetriever(vector_retriever, bm25_retriever)


def clear_bm25_cache() -> None:
    """Invalidate in-process lexical indexes after corpus mutation."""
    with _BM25_CACHE_LOCK:
        _BM25_CACHE.clear()
