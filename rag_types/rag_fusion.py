"""Fuse results from multiple query rewrites."""

import logging
from typing import Any

from contracts import LanguageModel, Retriever
from rag_types.multi_query import generate_queries
from rag_types.retrieval import retrieve_all
from retrieval.fusion import reciprocal_rank_fusion

logger = logging.getLogger(__name__)


def run(question: str, llm: LanguageModel, retriever: Retriever, n: int = 4) -> dict[str, Any]:
    queries = generate_queries(question, llm, n=n)
    all_queries = [question] + queries
    retrieved = retrieve_all(retriever, all_queries)
    fused = reciprocal_rank_fusion(retrieved)
    logger.debug("Fused %d query result lists into %d documents", len(all_queries), len(fused))

    return {
        "technique": "rag_fusion",
        "original_question": question,
        "generated_queries": queries,
        "queries": all_queries,
        "retrieved": retrieved,
        "fused": fused,
    }
