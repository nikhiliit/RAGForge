"""Retrieve with the original and a broader question."""

import logging
from typing import Any

from contracts import InvokableModel, Retriever
from prompt_router import PromptRouteContext, resolve_prompt
from rag_types.retrieval import retrieve_all
from usage import record_model_response

logger = logging.getLogger(__name__)


def generate_step_back_question(
    question: str,
    llm: InvokableModel,
    prompt_context: PromptRouteContext | None = None,
) -> str:
    prompt = resolve_prompt("step_back", prompt_context).spec.render_user(question=question)
    response = llm.invoke(prompt)
    record_model_response(response)
    return response.content.strip()


def run(question: str, llm: InvokableModel, retriever: Retriever) -> dict[str, Any]:
    step_back_question = generate_step_back_question(question, llm)
    if not step_back_question:
        logger.warning("Step-back returned empty text; using the original question")
        step_back_question = question
    all_queries = [question, step_back_question]
    retrieved = retrieve_all(retriever, all_queries)
    logger.debug("Retrieved with original and step-back questions")

    return {
        "technique": "step_back",
        "original_question": question,
        "step_back_question": step_back_question,
        "queries": all_queries,
        "retrieved": retrieved,
    }
