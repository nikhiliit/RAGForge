"""Retrieval-only pipeline for BEIR-style benchmark layers."""

from time import perf_counter
from typing import Any

from contracts import GenerationResult
from orchestration.contracts import PipelineConfig, PipelineRunResult
from orchestration.query import build_query_plan
from orchestration.retrieval import RetrievalOptions, RetrievalPipeline
from prompt_router import PromptRouteContext
from usage import UsageCounter, UsageTrackingEmbeddings, track_usage


class RetrievalOnlyPipeline:
    def __init__(
        self,
        config: PipelineConfig,
        retrieval_options: RetrievalOptions,
        *,
        llm: Any,
        environment_id: str,
        embedding_model: Any,
        rewrite_count: int = 4,
        decomposition_count: int = 3,
        prompt_context: PromptRouteContext | None = None,
    ) -> None:
        if config.active_retrieval:
            raise ValueError("Retrieval-only pipelines cannot use active generation retrieval")
        self.config = config
        self.environment_id = environment_id
        self.llm = llm
        self.rewrite_count = rewrite_count
        self.decomposition_count = decomposition_count
        self.prompt_context = prompt_context or PromptRouteContext()
        tracked_embeddings = (
            embedding_model
            if isinstance(embedding_model, UsageTrackingEmbeddings)
            else UsageTrackingEmbeddings(embedding_model)
        )
        self.retrieval = RetrievalPipeline(
            config,
            retrieval_options,
            llm=llm,
            embedding_model=tracked_embeddings,
            prompt_context=self.prompt_context,
        )

    def invoke(self, question: str, *, example_id: str) -> PipelineRunResult:
        started = perf_counter()
        usage = UsageCounter()
        with track_usage(usage):
            query_started = perf_counter()
            plan = build_query_plan(
                question,
                self.config.query_strategy,
                llm=self.llm,
                rewrite_count=self.rewrite_count,
                decomposition_count=self.decomposition_count,
                prompt_context=self.prompt_context,
            )
            query_latency = perf_counter() - query_started
            documents, trace = self.retrieval.retrieve_plan(plan)
        return PipelineRunResult(
            environment_id=self.environment_id,
            pipeline_id=self.config.pipeline_id,
            example_id=example_id,
            question=question,
            generation=GenerationResult(question=question, answer=""),
            initial_retrieval=trace,
            active_rounds=(),
            total_latency_seconds=perf_counter() - started,
            query_latency_seconds=query_latency,
            generation_latency_seconds=0.0,
            usage=usage.snapshot(),
        )

    def generate_without_context(self, question: str) -> str:
        raise RuntimeError("Retrieval-only pipelines do not generate answers")
