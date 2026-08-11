"""Canonical 96-pipeline matrix."""

from itertools import product

from orchestration.contracts import PipelineConfig, QueryStrategy, SearchMethod

BASIC_RAG = PipelineConfig(
    query_strategy=QueryStrategy.DIRECT,
    search_method=SearchMethod.VECTOR,
    refine=False,
    rerank=False,
    active_retrieval=False,
)


def build_pipeline_matrix() -> tuple[PipelineConfig, ...]:
    pipelines = tuple(
        PipelineConfig(
            query_strategy=query_strategy,
            search_method=search_method,
            refine=refine,
            rerank=rerank,
            active_retrieval=active,
        )
        for query_strategy, search_method, refine, rerank, active in product(
            QueryStrategy,
            SearchMethod,
            (False, True),
            (False, True),
            (False, True),
        )
    )
    if len(pipelines) != 96 or len({item.pipeline_id for item in pipelines}) != 96:
        raise RuntimeError("The orchestration matrix must contain 96 unique pipelines")
    return pipelines


def build_retrieval_matrix() -> tuple[PipelineConfig, ...]:
    """Matrix containing only stages that can affect ranked retrieval."""
    pipelines = tuple(
        PipelineConfig(
            query_strategy=query_strategy,
            search_method=search_method,
            refine=False,
            rerank=rerank,
            active_retrieval=False,
        )
        for query_strategy, search_method, rerank in product(
            QueryStrategy,
            SearchMethod,
            (False, True),
        )
    )
    if len(pipelines) != 24 or len({item.pipeline_id for item in pipelines}) != 24:
        raise RuntimeError("The retrieval matrix must contain 24 unique pipelines")
    return pipelines
