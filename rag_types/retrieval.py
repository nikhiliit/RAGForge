"""Retrieval execution helpers shared across RAG types."""

from concurrent.futures import ThreadPoolExecutor


def retrieve_all(retriever, queries):
    """Run independent retrieval calls concurrently, preserving query order."""
    with ThreadPoolExecutor(max_workers=max(1, min(len(queries), 8))) as executor:
        return list(executor.map(retriever.invoke, queries))
