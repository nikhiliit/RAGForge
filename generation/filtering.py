"""Generation relevance and PII middleware."""

from typing import Literal, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState, PIIMiddleware
from langchain_core.documents import Document

from generation.prompts import build_human_message
from generation.security import redact_secrets
from prompt_router import PromptRouteContext
from retrieval.fusion import document_key


class RagAgentState(AgentState):
    """State required to rebuild filtered context."""

    question: NotRequired[str]
    documents: NotRequired[list[Document]]
    threshold: NotRequired[float | None]
    retrieval_scope: NotRequired[object]
    output_instruction: NotRequired[str | None]
    prompt_context: NotRequired[PromptRouteContext | None]


class RelevanceFilterMiddleware(AgentMiddleware):
    """Filter and deduplicate context before the first model call."""

    state_schema = RagAgentState

    def before_model(self, state, runtime):
        if len(state["messages"]) != 1:
            return None

        documents = state.get("documents") or []
        threshold = state.get("threshold")

        if threshold is not None:
            documents = [
                document
                for document in documents
                if document.metadata.get("relevance_score", threshold) >= threshold
            ]

        seen = set()
        deduplicated = []
        for document in documents:
            key = document_key(document)
            if key in seen:
                continue
            seen.add(key)
            deduplicated.append(
                document.model_copy(update={"page_content": redact_secrets(document.page_content)})
            )

        question = state.get("question", "")
        return {
            "messages": [
                build_human_message(
                    question,
                    deduplicated,
                    retrieval_scope=state.get("retrieval_scope"),
                    output_instruction=state.get("output_instruction"),
                    prompt_context=state.get("prompt_context"),
                )
            ]
        }


def get_security_middleware(
    pii_types: tuple[str, ...] = ("email", "credit_card"),
    strategy: Literal["block", "redact", "mask", "hash"] = "redact",
):
    """One PIIMiddleware per configured type -- the security-filtering piece."""
    return [PIIMiddleware(pii_type, strategy=strategy) for pii_type in pii_types]
