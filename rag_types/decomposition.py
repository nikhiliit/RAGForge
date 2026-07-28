"""Retrieve independently for decomposed sub-questions."""

import logging
from typing import List

from pydantic import BaseModel

from rag_types.retrieval import retrieve_all
from prompting import get_prompt

logger = logging.getLogger(__name__)
DECOMPOSITION_PROMPT = get_prompt("decomposition").user_template


class SubQuestions(BaseModel):
    questions: List[str]


def generate_sub_questions(question, llm, n=3):
    structured_llm = llm.with_structured_output(SubQuestions)
    prompt = get_prompt("decomposition").render_user(question=question, n=n)
    response = structured_llm.invoke(prompt)
    return response.questions


def run(question, llm, retriever, n=3):
    sub_questions = generate_sub_questions(question, llm, n=n)
    if not sub_questions:
        logger.warning("Decomposition returned no questions; using the original")
        sub_questions = [question]
    retrieved = retrieve_all(retriever, sub_questions)
    logger.debug("Retrieved across %d sub-questions", len(sub_questions))

    return {
        "technique": "decomposition",
        "original_question": question,
        "sub_questions": sub_questions,
        "queries": sub_questions,
        "retrieved": retrieved,
    }
