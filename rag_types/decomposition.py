"""Retrieve independently for decomposed sub-questions."""

import logging
from typing import Any

from pydantic import BaseModel

from contracts import LanguageModel, Retriever
from prompt_router import PromptRouteContext, resolve_prompt
from rag_types.retrieval import retrieve_all
from rag_types.structured import invoke_structured

logger = logging.getLogger(__name__)


class SubQuestions(BaseModel):
    questions: list[str]


def generate_sub_questions(
    question: str,
    llm: LanguageModel,
    n: int = 3,
    prompt_context: PromptRouteContext | None = None,
) -> list[str]:
    prompt = resolve_prompt("decomposition", prompt_context).spec.render_user(
        question=question,
        n=n,
    )
    response = invoke_structured(llm, SubQuestions, prompt)
    return response.questions


def run(question: str, llm: LanguageModel, retriever: Retriever, n: int = 3) -> dict[str, Any]:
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
