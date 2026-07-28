"""Retrieve with the original and a broader question."""

import logging
from rag_types.retrieval import retrieve_all
from prompting import get_prompt

logger = logging.getLogger(__name__)
STEP_BACK_PROMPT = get_prompt("step_back").user_template


def generate_step_back_question(question, llm):
    prompt = get_prompt("step_back").render_user(question=question)
    return llm.invoke(prompt).content.strip()


def run(question, llm, retriever):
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
