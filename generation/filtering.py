"""Generation relevance and PII middleware."""

import re
from typing import NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState, PIIMiddleware
from langchain_core.documents import Document

from generation.prompts import build_human_message
from retrieval.fusion import document_key

_SECRET_PATTERNS = (
    re.compile(r"\b(?:sk|rk)-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(
        r"(?i)\b(?:api[_ -]?key|access[_ -]?token|client[_ -]?secret)"
        r"\s*[:=]\s*[\"']?[A-Za-z0-9_./+=-]{8,}"
    ),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
)


def redact_secrets(value: str) -> str:
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub("[REDACTED_SECRET]", value)
    return value


class RagAgentState(AgentState):
    """State required to rebuild filtered context."""

    question: NotRequired[str]
    documents: NotRequired[list[Document]]
    threshold: NotRequired[float | None]
    retrieval_scope: NotRequired[object]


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
                document for document in documents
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
        return {"messages": [build_human_message(
            question,
            deduplicated,
            retrieval_scope=state.get("retrieval_scope"),
        )]}


def get_security_middleware(pii_types=("email", "credit_card"), strategy="redact"):
    """One PIIMiddleware per configured type -- the security-filtering piece."""
    return [PIIMiddleware(pii_type, strategy=strategy) for pii_type in pii_types]
