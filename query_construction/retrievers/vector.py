"""Vector query construction and similarity search."""

import logging
from typing import Any

from langchain_core.documents import Document

from ingestion.storage.vectors import get_vectorstore
from models.embeddings import get_embedding_model

logger = logging.getLogger(__name__)


def construct_query_vector(question: str, embedding_model: Any = None) -> list[float]:
    embedding_model = embedding_model or get_embedding_model()
    return embedding_model.embed_query(question)


def ask(
    question: str,
    *,
    collection_name: str = "rag_docs",
    k: int = 4,
    search_type: str = "similarity",
    score_threshold: float | None = None,
    fetch_k: int = 20,
    embedding_model: Any = None,
    vectorstore: Any = None,
) -> tuple[list[float], list[Document]]:
    """Embed a question and search the configured vector store."""
    embedding_model = embedding_model or get_embedding_model()
    query_vector = construct_query_vector(question, embedding_model)
    vectorstore = vectorstore or get_vectorstore(
        collection_name, embedding_model=embedding_model
    )

    if search_type == "mmr":
        documents = vectorstore.max_marginal_relevance_search_by_vector(
            query_vector, k=k, fetch_k=fetch_k
        )
    elif score_threshold is not None:
        scored = vectorstore.similarity_search_with_score_by_vector(query_vector, k=k)
        documents = [
            document for document, score in scored if score <= score_threshold
        ]
    else:
        documents = vectorstore.similarity_search_by_vector(query_vector, k=k)

    logger.debug("Retrieved %d documents", len(documents))
    return query_vector, documents
