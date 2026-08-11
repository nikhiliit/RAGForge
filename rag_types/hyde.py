"""Retrieve with a hypothetical answer document."""

import logging
from typing import Any

from contracts import InvokableModel, Retriever
from prompt_router import PromptRouteContext, resolve_prompt
from usage import record_model_response

logger = logging.getLogger(__name__)


def generate_hypothetical_document(
    question: str,
    llm: InvokableModel,
    prompt_context: PromptRouteContext | None = None,
) -> str:
    prompt = resolve_prompt("hyde", prompt_context).spec.render_user(question=question)
    response = llm.invoke(prompt)
    record_model_response(response)
    return response.content


def run(question: str, llm: InvokableModel, retriever: Retriever) -> dict[str, Any]:
    hypothetical_doc = generate_hypothetical_document(question, llm)
    if not hypothetical_doc.strip():
        logger.warning("HyDE returned empty text; using the original question")
        hypothetical_doc = question
    documents = retriever.invoke(hypothetical_doc)
    logger.debug("Retrieved %d documents with HyDE", len(documents))

    return {
        "technique": "hyde",
        "original_question": question,
        "hypothetical_document": hypothetical_doc,
        "queries": [hypothetical_doc],
        "retrieved": [documents],
    }
