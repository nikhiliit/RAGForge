"""Direct retrieval without query transformation."""

import logging

logger = logging.getLogger(__name__)


def run(question, llm, retriever):
    documents = retriever.invoke(question)
    logger.debug("Retrieved %d documents", len(documents))

    return {
        "technique": "direct",
        "original_question": question,
        "queries": [question],
        "retrieved": [documents],
    }
