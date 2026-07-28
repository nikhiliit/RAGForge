"""Retrieve with multiple query rewrites."""

import logging
from typing import List

from pydantic import BaseModel

from rag_types.retrieval import retrieve_all
from prompting import get_prompt

logger = logging.getLogger(__name__)
MULTI_QUERY_PROMPT = get_prompt("multi_query").user_template


class MultiQueries(BaseModel):
    queries: List[str]


def generate_queries(question, llm, n=4):
    structured_llm = llm.with_structured_output(MultiQueries)
    prompt = get_prompt("multi_query").render_user(question=question, n=n)
    response = structured_llm.invoke(prompt)
    return response.queries


def run(question, llm, retriever, n=4):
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
