"""Reproducible runtime profiles for API and fully local RAG runs."""

from dataclasses import asdict, dataclass

from exceptions import ConfigurationError
from settings import AppSettings, value


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    vector_backend: str
    embedding_backend: str
    embedding_model: str
    llm_backend: str
    llm_model: str
    judge_backend: str
    judge_model: str
    chroma_persist_directory: str = "data/chroma"
    embedding_base_url: str | None = None
    llm_base_url: str | None = None
    judge_base_url: str | None = None

    def as_dict(self):
        return asdict(self)


def _profiles():
    vllm_llm_model = value("VLLM_LLM_MODEL", "Qwen/Qwen3-14B")
    vllm_embedding_model = value(
        "VLLM_EMBEDDING_MODEL",
        "Qwen/Qwen3-VL-Embedding-2B",
    )
    return {
        "api_pg_openai": RuntimeProfile(
            name="api_pg_openai",
            vector_backend="pgvector",
            embedding_backend="openai",
            embedding_model=value("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            llm_backend="openai",
            llm_model=value("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            judge_backend="openai",
            judge_model=value("OPENAI_JUDGE_MODEL", "gpt-4o-mini"),
        ),
        "local_chroma_qwen": RuntimeProfile(
            name="local_chroma_qwen",
            vector_backend="chroma",
            embedding_backend="vllm",
            embedding_model=vllm_embedding_model,
            llm_backend="vllm",
            llm_model=vllm_llm_model,
            judge_backend="vllm",
            judge_model=value("VLLM_JUDGE_MODEL", vllm_llm_model),
            chroma_persist_directory=value("CHROMA_PERSIST_DIRECTORY", "data/chroma"),
            embedding_base_url=value(
                "VLLM_EMBEDDING_BASE_URL",
                "http://localhost:8001/v1",
            ),
            llm_base_url=value("VLLM_BASE_URL", "http://localhost:8000/v1"),
            judge_base_url=value(
                "VLLM_JUDGE_BASE_URL",
                value("VLLM_BASE_URL", "http://localhost:8000/v1"),
            ),
        ),
        "cloud_a100_qwen": RuntimeProfile(
            name="cloud_a100_qwen",
            vector_backend="chroma",
            embedding_backend="vllm",
            embedding_model=vllm_embedding_model,
            llm_backend="vllm",
            llm_model=vllm_llm_model,
            judge_backend="vllm",
            judge_model=value("VLLM_JUDGE_MODEL", "Qwen/Qwen3-VL-2B-Instruct"),
            chroma_persist_directory=value("CHROMA_PERSIST_DIRECTORY", "data/chroma"),
            embedding_base_url=value(
                "VLLM_EMBEDDING_BASE_URL",
                "http://localhost:8002/v1",
            ),
            llm_base_url=value("VLLM_BASE_URL", "http://localhost:8000/v1"),
            judge_base_url=value("VLLM_JUDGE_BASE_URL", "http://localhost:8001/v1"),
        ),
    }


def profile_names():
    return tuple(_profiles())


def get_runtime_profile(profile=None):
    """Resolve a profile name/object; API + PGVector remains the default."""
    if isinstance(profile, RuntimeProfile):
        return profile
    name = profile or AppSettings.from_env().rag_profile
    profiles = _profiles()
    if name not in profiles:
        raise ConfigurationError(
            f"Unknown RAG profile '{name}'. Choose from: {', '.join(profiles)}"
        )
    return profiles[name]
