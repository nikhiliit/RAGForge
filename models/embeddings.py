import logging
import math
from collections.abc import Sequence
from typing import Any

import httpx
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from exceptions import ConfigurationError, UnsupportedBackendError
from models.runtime import get_runtime_profile
from settings import AppSettings, value
from reliability import retry_call

logger = logging.getLogger(__name__)


class VllmEmbeddings(Embeddings):
    def __init__(
        self,
        *,
        model_name: str,
        base_url: str,
        input_type: str = "default",
        timeout: float = 120.0,
    ) -> None:
        self.model_name = model_name
        self.input_type = input_type
        root_url = base_url.removesuffix("/").removesuffix("/v1")
        self.endpoint = f"{root_url}/v2/embed"
        self.client = httpx.Client(timeout=timeout)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        settings = AppSettings.from_env()
        def request():
            response = self.client.post(
                self.endpoint,
                json={
                    "model": self.model_name,
                    "input_type": self.input_type,
                    "texts": texts,
                    "embedding_types": ["float"],
                },
            )
            response.raise_for_status()
            return response

        response = retry_call(
            request,
            attempts=settings.request_max_retries + 1,
            backoff_seconds=settings.request_retry_backoff_seconds,
            retryable=lambda exc: (
                isinstance(exc, (httpx.TimeoutException, httpx.NetworkError))
                or (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code in {408, 429, 500, 502, 503, 504}
                )
            ),
        )
        vectors = _response_vectors(response.json())
        if len(vectors) != len(texts):
            raise ValueError(
                f"vLLM returned {len(vectors)} embeddings for {len(texts)} texts"
            )
        return [_normalize(vector) for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def _response_vectors(payload: dict[str, Any]) -> list[list[float]]:
    embeddings = payload.get("embeddings")
    if not isinstance(embeddings, dict):
        raise ValueError("vLLM embedding response has no embeddings object")
    vectors = embeddings.get("float")
    if not isinstance(vectors, list):
        raise ValueError("vLLM embedding response has no float vectors")
    return [[float(value) for value in vector] for vector in vectors]


def _normalize(vector: Sequence[float]) -> list[float]:
    magnitude = math.sqrt(sum(value * value for value in vector))
    if magnitude == 0:
        return list(vector)
    return [value / magnitude for value in vector]


def _local_device():
    configured = value("LOCAL_EMBEDDING_DEVICE")
    if configured:
        return configured
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def get_embedding_model(profile=None):
    runtime = get_runtime_profile(profile)
    if runtime.embedding_backend == "openai":
        if not AppSettings.from_env().openai_api_key:
            raise ConfigurationError("OPENAI_API_KEY environment variable is not set")
        logger.info("Using OpenAI embedding model %s", runtime.embedding_model)
        settings = AppSettings.from_env()
        return OpenAIEmbeddings(
            model=runtime.embedding_model,
            request_timeout=settings.request_timeout_seconds,
            max_retries=settings.request_max_retries,
        )

    if runtime.embedding_backend == "huggingface":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:
            raise ImportError("Local embeddings require 'langchain-huggingface'. Install project requirements.") from exc
        device = _local_device()
        logger.info("Using local embedding model %s on %s", runtime.embedding_model, device)
        return HuggingFaceEmbeddings(
            model=runtime.embedding_model,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
            query_encode_kwargs={"normalize_embeddings": True},
        )

    if runtime.embedding_backend == "vllm":
        if not runtime.embedding_base_url:
            raise ConfigurationError("vLLM embedding profile requires a base URL")
        logger.info(
            "Using vLLM embedding model %s at %s",
            runtime.embedding_model,
            runtime.embedding_base_url,
        )
        return VllmEmbeddings(
            model_name=runtime.embedding_model,
            base_url=runtime.embedding_base_url,
            input_type=value("VLLM_EMBEDDING_INPUT_TYPE", "default"),
            timeout=float(AppSettings.from_env().request_timeout_seconds),
        )

    raise UnsupportedBackendError(
        f"Unsupported embedding backend: {runtime.embedding_backend}"
    )
