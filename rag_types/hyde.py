"""Retrieve with a hypothetical answer document."""

import logging
from prompting import get_prompt

logger = logging.getLogger(__name__)
HYDE_PROMPT = get_prompt("hyde").user_template


def generate_hypothetical_document(question, llm):
    prompt = get_prompt("hyde").render_user(question=question)
    return llm.invoke(prompt).content


def run(question, llm, retriever):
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
