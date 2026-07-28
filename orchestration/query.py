"""Query planning for all supported strategies."""

from typing import Any

from orchestration.contracts import MergeMethod, QueryPlan, QueryStrategy
from rag_types.decomposition import generate_sub_questions
from rag_types.hyde import generate_hypothetical_document
from rag_types.multi_query import generate_queries
from rag_types.step_back import generate_step_back_question


def build_query_plan(
    question: str,
    strategy: QueryStrategy,
    *,
    llm: Any,
    rewrite_count: int = 4,
    decomposition_count: int = 3,
) -> QueryPlan:
    if strategy is QueryStrategy.DIRECT:
        return QueryPlan(question, (question,), MergeMethod.SINGLE)

    if strategy is QueryStrategy.HYDE:
        hypothetical = generate_hypothetical_document(question, llm).strip() or question
        return QueryPlan(
            question,
            (hypothetical,),
            MergeMethod.SINGLE,
            {"hypothetical_document": hypothetical},
        )

    if strategy in {QueryStrategy.MULTI_QUERY, QueryStrategy.RAG_FUSION}:
        rewrites = tuple(generate_queries(question, llm, n=rewrite_count))
        merge_method = (
            MergeMethod.RRF
            if strategy is QueryStrategy.RAG_FUSION
            else MergeMethod.UNIQUE_UNION
        )
        return QueryPlan(question, (question, *rewrites), merge_method)

    if strategy is QueryStrategy.DECOMPOSITION:
        questions = tuple(
            generate_sub_questions(question, llm, n=decomposition_count)
        ) or (question,)
        return QueryPlan(question, questions, MergeMethod.UNIQUE_UNION)

    if strategy is QueryStrategy.STEP_BACK:
        broader = generate_step_back_question(question, llm) or question
        return QueryPlan(
            question,
            (question, broader),
            MergeMethod.UNIQUE_UNION,
        )

    raise ValueError(f"Unsupported query strategy: {strategy}")
