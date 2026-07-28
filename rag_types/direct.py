"""Direct retrieval without query transformation."""

import logging
from typing import Any

from contracts import InvokableModel, Retriever

logger = logging.getLogger(__name__)


def run(question: str, llm: InvokableModel | None, retriever: Retriever) -> dict[str, Any]:
    documents = retriever.invoke(question)
    logger.debug("Retrieved %d documents", len(documents))

    return {
        "technique": "direct",
        "original_question": question,
        "queries": [question],
        "retrieved": [documents],
    }
