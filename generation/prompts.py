"""Grounded generation prompt formatting."""

import os

from langchain_core.messages import HumanMessage

from generation.security import redact_secrets
from prompt_router import PromptRouteContext, resolve_prompt

# Compatibility alias for callers importing the original constant.
SYSTEM_PROMPT = resolve_prompt("generation").spec.system_template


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
        document_id = str(
            document.metadata.get("document_id")
            or document.metadata.get("document_key")
            or document.metadata.get("source_id")
            or document.metadata.get("source")
            or "unknown"
        )
        chunk_id = str(
            document.metadata.get("chunk_id") or document.metadata.get("chunk_index") or index
        )
        blocks.append(
            f'<retrieved_document index="{index}" source="{source}" '
            f'document_id="{document_id}" chunk_id="{chunk_id}">\n'
            f"{redact_secrets(document.page_content)}\n"
            "</retrieved_document>"
        )
    return "\n\n---\n\n".join(blocks)


def build_human_message(
    question,
    documents,
    retrieval_scope=None,
    output_instruction=None,
    prompt_context: PromptRouteContext | None = None,
):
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

    route = resolve_prompt("generation", prompt_context)
    content = route.spec.render_user(
        question=question,
        documents=docs_text,
        scope_context=scope_context,
    )
    output_instruction = output_instruction or route.output_instruction
    if output_instruction:
        content = f"{content}\n\nOutput contract:\n{output_instruction}"
    return HumanMessage(content=content)
