"""End-to-end pipeline execution."""

from collections.abc import Callable
from contextvars import ContextVar
from time import perf_counter
from typing import Any

from langchain_core.documents import Document

from generation.agent import get_generation_agent, run_generation_agent
from observability import span
from orchestration.contracts import PipelineConfig, PipelineRunResult
from orchestration.query import build_query_plan
from orchestration.retrieval import RetrievalOptions, RetrievalPipeline
from usage import UsageCounter, UsageTrackingEmbeddings, track_usage

_FOLLOW_UP: ContextVar[Callable[[str], list[Document]] | None] = ContextVar(
    "ragforge_follow_up_retrieval",
    default=None,
)


def _dispatch_follow_up(query: str) -> list[Document]:
    """Route the agent's retrieve tool to the invocation that is running.

    The agent graph is built once per pipeline, so the per-invocation
    follow-up callback cannot be baked into the tool; a context variable
    keeps concurrent invocations from seeing each other's retrieval rounds,
    the same propagation contract usage tracking already relies on.
    """
    follow_up = _FOLLOW_UP.get()
    return follow_up(query) if follow_up is not None else []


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
        tracked_embeddings = (
            UsageTrackingEmbeddings(embedding_model)
            if embedding_model is not None
            and not isinstance(embedding_model, UsageTrackingEmbeddings)
            else embedding_model
        )
        self.retrieval = RetrievalPipeline(
            config,
            retrieval_options,
            llm=llm,
            embedding_model=tracked_embeddings,
        )
        # Building the agent graph is invocation-independent, so pay for it
        # once per pipeline rather than once per example.
        self._agent = get_generation_agent(
            llm=llm,
            collection_name=self.retrieval.options.collection_name,
            max_retrieval_calls=max_active_rounds,
            enable_active_retrieval=config.active_retrieval,
            retrieve_documents=_dispatch_follow_up if config.active_retrieval else None,
        )

    def invoke(
        self,
        question: str,
        *,
        example_id: str,
    ) -> PipelineRunResult:
        started = perf_counter()
        usage = UsageCounter()
        with track_usage(usage):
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
            follow_up_token = _FOLLOW_UP.set(
                retrieve_follow_up if self.config.active_retrieval else None
            )
            try:
                with span("rag.generation", pipeline_id=self.config.pipeline_id):
                    generation = run_generation_agent(self._agent, question, documents)
            finally:
                _FOLLOW_UP.reset(follow_up_token)
            usage.record_generation(generation)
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
            usage=usage.snapshot(),
        )
