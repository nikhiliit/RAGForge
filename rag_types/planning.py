"""Typed query-planning registry shared by orchestration and legacy runners."""

from typing import Protocol

from contracts import LanguageModel
from orchestration.contracts import MergeMethod, QueryPlan, QueryStrategy
from prompt_router import PromptRouteContext
from rag_types.decomposition import generate_sub_questions
from rag_types.hyde import generate_hypothetical_document
from rag_types.multi_query import generate_queries
from rag_types.step_back import generate_step_back_question


class QueryPlanner(Protocol):
    def __call__(
        self,
        question: str,
        llm: LanguageModel,
        rewrite_count: int,
        decomposition_count: int,
        prompt_context: PromptRouteContext,
    ) -> QueryPlan: ...


def _direct(
    question: str,
    llm: LanguageModel,
    rewrite_count: int,
    decomposition_count: int,
    prompt_context: PromptRouteContext,
) -> QueryPlan:
    return QueryPlan(question, (question,), MergeMethod.SINGLE)


def _hyde(
    question: str,
    llm: LanguageModel,
    rewrite_count: int,
    decomposition_count: int,
    prompt_context: PromptRouteContext,
) -> QueryPlan:
    hypothetical = generate_hypothetical_document(question, llm, prompt_context).strip() or question
    return QueryPlan(
        question,
        (hypothetical,),
        MergeMethod.SINGLE,
        {"hypothetical_document": hypothetical},
    )


def _multi_query(
    question: str,
    llm: LanguageModel,
    rewrite_count: int,
    decomposition_count: int,
    prompt_context: PromptRouteContext,
) -> QueryPlan:
    rewrites = tuple(
        generate_queries(question, llm, n=rewrite_count, prompt_context=prompt_context)
    )
    return QueryPlan(question, (question, *rewrites), MergeMethod.UNIQUE_UNION)


def _rag_fusion(
    question: str,
    llm: LanguageModel,
    rewrite_count: int,
    decomposition_count: int,
    prompt_context: PromptRouteContext,
) -> QueryPlan:
    rewrites = tuple(
        generate_queries(question, llm, n=rewrite_count, prompt_context=prompt_context)
    )
    return QueryPlan(question, (question, *rewrites), MergeMethod.RRF)


def _decomposition(
    question: str,
    llm: LanguageModel,
    rewrite_count: int,
    decomposition_count: int,
    prompt_context: PromptRouteContext,
) -> QueryPlan:
    questions = tuple(
        generate_sub_questions(
            question,
            llm,
            n=decomposition_count,
            prompt_context=prompt_context,
        )
    ) or (question,)
    return QueryPlan(question, questions, MergeMethod.UNIQUE_UNION)


def _step_back(
    question: str,
    llm: LanguageModel,
    rewrite_count: int,
    decomposition_count: int,
    prompt_context: PromptRouteContext,
) -> QueryPlan:
    broader = generate_step_back_question(question, llm, prompt_context) or question
    return QueryPlan(question, (question, broader), MergeMethod.UNIQUE_UNION)


PLANNERS: dict[QueryStrategy, QueryPlanner] = {
    QueryStrategy.DIRECT: _direct,
    QueryStrategy.MULTI_QUERY: _multi_query,
    QueryStrategy.HYDE: _hyde,
    QueryStrategy.DECOMPOSITION: _decomposition,
    QueryStrategy.STEP_BACK: _step_back,
    QueryStrategy.RAG_FUSION: _rag_fusion,
}


def build_query_plan(
    question: str,
    strategy: QueryStrategy,
    *,
    llm: LanguageModel,
    rewrite_count: int = 4,
    decomposition_count: int = 3,
    prompt_context: PromptRouteContext | None = None,
) -> QueryPlan:
    """Build a query plan through the canonical strategy registry."""
    try:
        planner = PLANNERS[strategy]
    except KeyError as exc:
        raise ValueError(f"Unsupported query strategy: {strategy}") from exc
    return planner(
        question,
        llm,
        rewrite_count,
        decomposition_count,
        prompt_context or PromptRouteContext(),
    )
