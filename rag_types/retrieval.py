"""Retrieval execution helpers shared across RAG types."""

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

from contracts import Document, Retriever
from usage import context_callable


def retrieve_all(retriever: Retriever, queries: Iterable[str]) -> list[list[Document]]:
    """Run independent retrieval calls concurrently, preserving query order."""
    queries = list(queries)
    if not queries:
        return []
    operations = [
        context_callable(lambda query=query: retriever.invoke(query)) for query in queries
    ]
    with ThreadPoolExecutor(max_workers=max(1, min(len(queries), 8))) as executor:
        return list(executor.map(lambda operation: operation(), operations))
