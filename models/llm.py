import logging
from typing import Any, cast

from langchain_openai import ChatOpenAI

from exceptions import ConfigurationError, UnsupportedBackendError
from models.runtime import get_runtime_profile
from settings import AppSettings

logger = logging.getLogger(__name__)


def _request_timeout():
    return AppSettings.from_env().request_timeout_seconds


def get_llm(model_name=None, profile=None, role="generation"):
    """Build the chat model selected by a runtime profile.

    ``role='judge'`` permits a distinct judge model while all other RAG
    roles use the profile's main LLM. The old no-argument behavior remains
    OpenAI ``gpt-4o-mini`` through the default profile.
    """
    runtime = get_runtime_profile(profile)
    backend = runtime.judge_backend if role == "judge" else runtime.llm_backend
    selected_model = model_name or (runtime.judge_model if role == "judge" else runtime.llm_model)
    timeout = _request_timeout()

    if backend == "openai":
        if not AppSettings.from_env().openai_api_key:
            raise ConfigurationError("OPENAI_API_KEY environment variable is not set")
        logger.info("Using OpenAI %s model %s", role, selected_model)
        return ChatOpenAI(
            model=selected_model,
            temperature=0,
            timeout=timeout,
            max_retries=AppSettings.from_env().request_max_retries,
        )

    if backend == "vllm":
        base_url = (
            runtime.judge_base_url
            if role == "judge" and runtime.judge_base_url
            else runtime.llm_base_url
        )
        if not base_url:
            raise ConfigurationError("vLLM profile requires a base URL")
        logger.info("Using vLLM %s model %s", role, selected_model)
        return ChatOpenAI(
            model=selected_model,
            temperature=0,
            timeout=timeout,
            base_url=base_url,
            api_key=cast(Any, "EMPTY"),
            max_retries=AppSettings.from_env().request_max_retries,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

    raise UnsupportedBackendError(f"Unsupported LLM backend: {backend}")
