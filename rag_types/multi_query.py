"""Retrieve with multiple query rewrites."""

import logging
from typing import Any

from pydantic import BaseModel

from contracts import LanguageModel, Retriever
from prompt_router import PromptRouteContext, resolve_prompt
from rag_types.retrieval import retrieve_all
from rag_types.structured import invoke_structured

logger = logging.getLogger(__name__)


class MultiQueries(BaseModel):
    queries: list[str]


def generate_queries(
    question: str,
    llm: LanguageModel,
    n: int = 4,
    prompt_context: PromptRouteContext | None = None,
) -> list[str]:
    prompt = resolve_prompt("multi_query", prompt_context).spec.render_user(
        question=question,
        n=n,
    )
    response = invoke_structured(llm, MultiQueries, prompt)
    return response.queries


def run(question: str, llm: LanguageModel, retriever: Retriever, n: int = 4) -> dict[str, Any]:
    queries = generate_queries(question, llm, n=n)
    logger.debug("Generated %d query variations", len(queries))

    all_queries = [question] + queries
    retrieved = retrieve_all(retriever, all_queries)
    logger.debug("Retrieved across %d queries", len(all_queries))

    return {
        "technique": "multi_query",
        "original_question": question,
        "generated_queries": queries,
        "queries": all_queries,
        "retrieved": retrieved,
    }
