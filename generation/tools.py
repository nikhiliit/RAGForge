"""Active-retrieval tool construction."""

from collections.abc import Callable

from langchain_core.documents import Document
from langchain_core.tools import tool

from generation.prompts import format_documents
from ingestion.storage.vectors import get_retriever


def make_retrieve_tool(collection_name="rag_docs", k=4, metadata_filter=None):
    """Build a retrieve tool bound to one collection, for one agent instance."""

    @tool
    def retrieve(query: str) -> str:
        """Retrieve document chunks relevant to a query from the knowledge base.

        Call this again with a refined or follow-up query if the current
        evidence is insufficient to answer confidently, a claim needs
        verification, or more context is needed -- don't guess when you can
        check.
        """
        retrieval_kwargs = {"metadata_filter": metadata_filter} if metadata_filter else {}
        retriever = get_retriever(collection_name, k=k, **retrieval_kwargs)
        documents = retriever.invoke(query)
        return format_documents(documents)

    return retrieve


def make_retrieve_tool_from_callable(
    retrieve_documents: Callable[[str], list[Document]],
):
    """Build a tool from an injected retrieval pipeline."""

    @tool
    def retrieve(query: str) -> str:
        """Retrieve additional evidence for a follow-up query."""
        return format_documents(retrieve_documents(query))

    return retrieve
