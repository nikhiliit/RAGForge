"""Pipeline construction from runtime settings."""

from dataclasses import dataclass
from typing import Any

from models.embeddings import get_embedding_model
from models.llm import get_llm
from models.runtime import RuntimeProfile, get_runtime_profile
from orchestration.contracts import PipelineConfig
from orchestration.pipeline import RagPipeline
from orchestration.retrieval import RetrievalOptions
from prompt_router import PromptRouteContext


@dataclass(frozen=True)
class EnvironmentConfig:
    environment_id: str
    profile: str | RuntimeProfile
    collection_name: str
    rerank_backend: str | None = None
    rerank_model: str | None = None


def build_pipeline(
    config: PipelineConfig,
    environment: EnvironmentConfig,
    *,
    llm: Any = None,
    embedding_model: Any = None,
    retrieval_k: int = 10,
    candidate_k: int = 30,
    generation_top_n: int = 8,
    metadata_filter: dict[str, Any] | None = None,
    max_active_rounds: int = 2,
    output_instruction: str | None = None,
    prompt_context: PromptRouteContext | None = None,
) -> RagPipeline:
    runtime = get_runtime_profile(environment.profile)
    llm = llm or get_llm(profile=runtime)
    embedding_model = embedding_model or get_embedding_model(runtime)
    options = RetrievalOptions(
        collection_name=environment.collection_name,
        profile=runtime,
        retrieval_k=retrieval_k,
        candidate_k=candidate_k,
        generation_top_n=generation_top_n,
        rerank_backend=environment.rerank_backend,
        rerank_model=environment.rerank_model,
        metadata_filter=metadata_filter,
    )
    return RagPipeline(
        config,
        options,
        llm=llm,
        environment_id=environment.environment_id,
        embedding_model=embedding_model,
        max_active_rounds=max_active_rounds,
        output_instruction=output_instruction,
        prompt_context=prompt_context,
    )
