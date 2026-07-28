"""End-to-end pipeline execution."""

from time import perf_counter
from typing import Any

from generation.agent import generate_answer
from orchestration.contracts import PipelineConfig, PipelineRunResult
from orchestration.query import build_query_plan
from orchestration.retrieval import RetrievalOptions, RetrievalPipeline
from observability import span


class RagPipeline:
    def __init__(
        self,
        config: PipelineConfig,
        retrieval_options: RetrievalOptions,
        *,
        llm: Any,
        environment_id: str = "default",
        embedding_model: Any = None,
        rewrite_count: int = 4,
        decomposition_count: int = 3,
        max_active_rounds: int = 2,
    ) -> None:
        self.config = config
        self.environment_id = environment_id
        self.llm = llm
        self.rewrite_count = rewrite_count
        self.decomposition_count = decomposition_count
        self.max_active_rounds = max_active_rounds
        self.retrieval = RetrievalPipeline(
            config,
            retrieval_options,
            llm=llm,
            embedding_model=embedding_model,
        )

    def invoke(
        self,
        question: str,
        *,
        example_id: str,
    ) -> PipelineRunResult:
        started = perf_counter()
        query_started = perf_counter()
        with span(
            "rag.query_plan",
            pipeline_id=self.config.pipeline_id,
            strategy=self.config.query_strategy.value,
        ):
            plan = build_query_plan(
                question,
                self.config.query_strategy,
                llm=self.llm,
                rewrite_count=self.rewrite_count,
                decomposition_count=self.decomposition_count,
            )
        query_latency = perf_counter() - query_started
        with span("rag.retrieval", pipeline_id=self.config.pipeline_id):
            documents, initial_trace = self.retrieval.retrieve_plan(plan)
        active_traces = []

        def retrieve_follow_up(query: str):
            if len(active_traces) >= self.max_active_rounds:
                return []
            round_index = len(active_traces) + 1
            follow_up_documents, trace = self.retrieval.retrieve_follow_up(
                query,
                round_index=round_index,
            )
            active_traces.append(trace)
            return follow_up_documents

        generation_started = perf_counter()
        with span("rag.generation", pipeline_id=self.config.pipeline_id):
            generation = generate_answer(
                question,
                documents,
                llm=self.llm,
                collection_name=self.retrieval.options.collection_name,
                max_retrieval_calls=self.max_active_rounds,
                enable_active_retrieval=self.config.active_retrieval,
                retrieve_documents=(
                    retrieve_follow_up if self.config.active_retrieval else None
                ),
            )
        generation_latency = perf_counter() - generation_started
        return PipelineRunResult(
            environment_id=self.environment_id,
            pipeline_id=self.config.pipeline_id,
            example_id=example_id,
            question=question,
            generation=generation,
            initial_retrieval=initial_trace,
            active_rounds=tuple(active_traces),
            total_latency_seconds=perf_counter() - started,
            query_latency_seconds=query_latency,
            generation_latency_seconds=generation_latency,
        )
