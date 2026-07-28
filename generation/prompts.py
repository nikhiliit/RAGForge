"""Grounded generation prompt formatting."""

import os

from langchain_core.messages import HumanMessage

from generation.security import redact_secrets
from prompting import get_prompt

# Compatibility alias for callers importing the original constant.
SYSTEM_PROMPT = get_prompt("generation").system_template


def format_documents(documents):
    """Render documents as labeled, sourced blocks -- shared by the initial
    human message and the retrieve tool's return value, so a document looks
    the same to the model regardless of which retrieval round it came from.
    """
    if not documents:
        return "No relevant documents were retrieved."
    blocks = []
    for index, document in enumerate(documents, 1):
        source = os.path.basename(document.metadata.get("source", "unknown"))
        blocks.append(
            f'<retrieved_document index="{index}" source="{source}">\n'
            f"{redact_secrets(document.page_content)}\n"
            "</retrieved_document>"
        )
    return "\n\n---\n\n".join(blocks)


def build_human_message(question, documents, retrieval_scope=None):
    """The initial human message, before any filtering middleware runs.

    Each document is labeled with its source so the model (and a reader
    checking its answer) can tell which chunk supported which claim.
    """
    docs_text = format_documents(documents)

    scope_context = ""
    if retrieval_scope is not None:
        scope_context = (
            f"Selected Document: {retrieval_scope.display_name}\n"
            "The retrieved evidence is restricted to this document. Answer only about it.\n\n"
        )

    prompt = get_prompt("generation")
    content = prompt.render_user(
        question=question,
        documents=docs_text,
        scope_context=scope_context,
    )
    return HumanMessage(content=content)
