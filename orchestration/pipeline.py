"""End-to-end pipeline execution."""

import logging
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
from prompt_router import PromptRouteContext, resolve_prompt
from usage import UsageCounter, UsageTrackingEmbeddings, record_model_response, track_usage

_FOLLOW_UP: ContextVar[Callable[[str], list[Document]] | None] = ContextVar(
    "ragforge_follow_up_retrieval",
    default=None,
)
logger = logging.getLogger(__name__)


def _compact(value: str, limit: int = 300) -> str:
    value = " ".join(value.split())
    return value if len(value) <= limit else f"{value[: limit - 3]}..."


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
        output_instruction: str | None = None,
        prompt_context: PromptRouteContext | None = None,
    ) -> None:
        self.config = config
        self.environment_id = environment_id
        self.llm = llm
        self.rewrite_count = rewrite_count
        self.decomposition_count = decomposition_count
        self.max_active_rounds = max_active_rounds
        self.output_instruction = output_instruction
        self.prompt_context = prompt_context or PromptRouteContext()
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
            prompt_context=self.prompt_context,
        )
        # Building the agent graph is invocation-independent, so pay for it
        # once per pipeline rather than once per example.
        self._agent = get_generation_agent(
            llm=llm,
            collection_name=self.retrieval.options.collection_name,
            max_retrieval_calls=max_active_rounds,
            enable_active_retrieval=config.active_retrieval,
            retrieve_documents=_dispatch_follow_up if config.active_retrieval else None,
            prompt_context=self.prompt_context,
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
                    prompt_context=self.prompt_context,
                )
            logger.info(
                "query_plan_ready example_id=%s strategy=%s queries=%d query_text=%s",
                example_id,
                self.config.query_strategy.value,
                len(plan.retrieval_queries),
                " | ".join(_compact(query, 160) for query in plan.retrieval_queries),
            )
            query_latency = perf_counter() - query_started
            with span("rag.retrieval", pipeline_id=self.config.pipeline_id):
                documents, initial_trace = self.retrieval.retrieve_plan(plan)
            logger.info(
                "retrieval_complete example_id=%s phase=initial chunks=%d queries=%d latency_seconds=%.3f",
                example_id,
                len(initial_trace.documents),
                len(initial_trace.queries),
                initial_trace.latency_seconds,
            )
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
                logger.info(
                    "retrieval_complete example_id=%s phase=active round=%d query=%s chunks=%d latency_seconds=%.3f",
                    example_id,
                    round_index,
                    _compact(query),
                    len(trace.documents),
                    trace.latency_seconds,
                )
                return follow_up_documents

            generation_started = perf_counter()
            follow_up_token = _FOLLOW_UP.set(
                retrieve_follow_up if self.config.active_retrieval else None
            )
            try:
                with span("rag.generation", pipeline_id=self.config.pipeline_id):
                    generation = run_generation_agent(
                        self._agent,
                        question,
                        documents,
                        output_instruction=self.output_instruction,
                        prompt_context=self.prompt_context,
                    )
            finally:
                _FOLLOW_UP.reset(follow_up_token)
            usage.record_generation(generation)
            logger.info(
                "generation_complete example_id=%s model_calls=%d additional_retrieval_calls=%d answer=%s",
                example_id,
                generation.model_calls,
                generation.additional_retrieval_calls,
                _compact(generation.answer),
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
            usage=usage.snapshot(),
        )

    def generate_without_context(self, question: str) -> str:
        """Produce the paired no-context answer used by utilisation evaluation."""
        route = resolve_prompt("generation_baseline", self.prompt_context)
        prompt = (
            f"SYSTEM\n{route.spec.system_template}\n\nUSER\n"
            f"{route.spec.render_user(question=question)}"
        )
        response = self.llm.invoke(prompt)
        record_model_response(response)
        content = getattr(response, "content", response)
        return str(content)
