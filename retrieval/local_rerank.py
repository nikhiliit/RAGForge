"""Local cross-encoder reranking."""

import logging

from settings import RerankSettings

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_MODEL_CACHE = {}


def HuggingFaceCrossEncoder(*args, **kwargs):
    """Lazy adapter that keeps optional Torch dependencies out of import time."""
    from langchain_community.cross_encoders import (
        HuggingFaceCrossEncoder as CrossEncoder,
    )

    return CrossEncoder(*args, **kwargs)


def _is_qwen3_reranker(model):
    return "qwen3-reranker" in model.lower()


def _load_model(model):
    if model not in _MODEL_CACHE:
        model_kwargs = {}
        forced_device = RerankSettings.from_env().device
        if forced_device:
            model_kwargs["device"] = forced_device
        if _is_qwen3_reranker(model):
            model_kwargs["default_prompt_name"] = "query"
            model_kwargs["model_kwargs"] = {"torch_dtype": "auto"}

        logger.info("Loading local reranker %s", model)
        loaded = HuggingFaceCrossEncoder(model_name=model, model_kwargs=model_kwargs)
        logger.info("Local reranker device: %s", loaded.client.device)
        _MODEL_CACHE[model] = loaded
    return _MODEL_CACHE[model]


class ScoredCrossEncoderReranker:
    """Attach local relevance scores using the Cohere metadata contract."""

    def __init__(self, *, model, top_n):
        self.model = model
        self.top_n = top_n

    def compress_documents(self, documents, query, callbacks=None):
        scores = self.model.score([(query, document.page_content) for document in documents])
        ranked = sorted(
            zip(documents, scores, strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [
            document.model_copy(
                update={"metadata": {**document.metadata, "relevance_score": float(score)}}
            )
            for document, score in ranked[: self.top_n]
        ]


def get_reranker(top_n=10, model=DEFAULT_MODEL):
    return ScoredCrossEncoderReranker(model=_load_model(model), top_n=top_n)


def rerank(documents, query, top_n=10, model=DEFAULT_MODEL):
    reranker = get_reranker(top_n=top_n, model=model)
    return reranker.compress_documents(documents=documents, query=query)
