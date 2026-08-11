"""Reranking: reorder retrieved documents with a stronger, joint-relevance
model, keeping only the top_n most relevant survivors.

    s_i = f_rerank(q, d_i)
    d_(1), d_(2), ..., d_(n)   where s_(1) >= s_(2) >= ... >= s_(n)

Two backends behind the same interface:
- "cohere" (default) -- Cohere's rerank API, scores the query against each
  candidate jointly (a cross-encoder) rather than comparing
  independently-computed embeddings the way the first-stage retriever does.
- "local" (retrieval/local_rerank.py) -- an on-device cross-encoder model,
  no API cost or rate limit, at some quality tradeoff.

Pass backend explicitly, or set RERANK_BACKEND=local in the environment.
"""

from exceptions import ConfigurationError, UnsupportedBackendError
from settings import AppSettings, RerankSettings
from usage import record_reranker

DEFAULT_COHERE_MODEL = "rerank-v3.5"


def _cohere_reranker(top_n, model):
    try:
        from langchain_cohere import CohereRerank
    except ImportError as exc:
        raise ConfigurationError(
            "Cohere reranking requires the storage extra: pip install 'ragforge-modules[storage]'"
        ) from exc
    if not AppSettings.from_env().cohere_api_key:
        raise ConfigurationError("COHERE_API_KEY environment variable is not set")
    return CohereRerank(model=model or DEFAULT_COHERE_MODEL, top_n=top_n)


def _local_reranker(top_n, model):
    from retrieval.local_rerank import DEFAULT_MODEL
    from retrieval.local_rerank import get_reranker as get_local_reranker

    return get_local_reranker(top_n=top_n, model=model or DEFAULT_MODEL)


def get_reranker(top_n=10, model=None, backend=None):
    backend = backend or RerankSettings.from_env().backend
    if backend == "cohere":
        return _cohere_reranker(top_n, model)
    if backend == "local":
        return _local_reranker(top_n, model)
    raise UnsupportedBackendError(
        f"Unknown rerank backend '{backend}'. Choose 'cohere' or 'local'."
    )


def rerank(documents, query, top_n=10, model=None, backend=None):
    reranker = get_reranker(top_n=top_n, model=model, backend=backend)
    record_reranker()
    return reranker.compress_documents(documents=documents, query=query)
