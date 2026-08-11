"""Grounded generation with optional active retrieval."""

from collections.abc import Mapping, Sequence
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from contracts import GenerationResult
from generation.filtering import RelevanceFilterMiddleware, get_security_middleware
from generation.prompts import build_human_message
from generation.tools import make_retrieve_tool, make_retrieve_tool_from_callable
from models.llm import get_llm
from prompt_router import PromptRouteContext, resolve_prompt
from usage import estimate_cost_usd


def _content_text(content: Any) -> str:
    """Normalize LangChain text or content blocks to the public string contract."""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, Mapping):
                text = block.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
        if text_parts:
            return "\n".join(text_parts)
    return str(content)


def get_generation_agent(
    *,
    llm: Any = None,
    pii_types: tuple[str, ...] = ("email", "credit_card", "ip"),
    collection_name: str = "rag_docs",
    k: int = 4,
    max_retrieval_calls: int = 4,
    enable_active_retrieval: bool = True,
    retrieval_scope: Any = None,
    retrieve_documents: Any = None,
    prompt_context: PromptRouteContext | None = None,
) -> Any:
    llm = llm or get_llm()
    middleware = [RelevanceFilterMiddleware(), *get_security_middleware(pii_types)]
    tools = []
    if enable_active_retrieval:
        if retrieve_documents is not None:
            tools.append(make_retrieve_tool_from_callable(retrieve_documents))
        else:
            metadata_filter = retrieval_scope.metadata_filter if retrieval_scope else None
            tools.append(make_retrieve_tool(collection_name, k, metadata_filter=metadata_filter))
        # One initial model call plus one follow-up model call per permitted
        # retrieval round. The retrieval callback itself enforces the tool cap.
        middleware.append(
            ModelCallLimitMiddleware(
                run_limit=max_retrieval_calls + 1,
                exit_behavior="end",
            )
        )
    system_prompt = resolve_prompt("generation", prompt_context).spec.system_template
    return create_agent(model=llm, tools=tools, system_prompt=system_prompt, middleware=middleware)


def run_generation_agent(
    agent: Any,
    question: str,
    documents: Sequence[Document],
    *,
    threshold: float | None = None,
    retrieval_scope: Any = None,
    output_instruction: str | None = None,
    prompt_context: PromptRouteContext | None = None,
) -> GenerationResult:
    """Invoke a prebuilt generation agent and account for its model usage."""
    result = agent.invoke(
        {
            "messages": [
                build_human_message(
                    question,
                    documents,
                    retrieval_scope=retrieval_scope,
                    output_instruction=output_instruction,
                    prompt_context=prompt_context,
                )
            ],
            "question": question,
            "documents": documents,
            "threshold": threshold,
            "retrieval_scope": retrieval_scope,
            "output_instruction": output_instruction,
            "prompt_context": prompt_context,
        }
    )
    model_messages = [message for message in result["messages"] if isinstance(message, AIMessage)]
    additional_retrieval_calls = sum(
        len(getattr(message, "tool_calls", ()) or ()) for message in model_messages
    )
    input_tokens = 0
    output_tokens = 0
    for message in model_messages:
        usage = getattr(message, "usage_metadata", None) or {}
        input_tokens += int(usage.get("input_tokens", 0) or 0)
        output_tokens += int(usage.get("output_tokens", 0) or 0)
    return GenerationResult(
        question=question,
        answer=_content_text(result["messages"][-1].content),
        additional_retrieval_calls=additional_retrieval_calls,
        model_calls=len(model_messages),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost_usd=estimate_cost_usd(input_tokens, output_tokens),
        metadata={"usage_source": "model_message_usage_metadata"},
    )


def generate_answer(
    question: str,
    documents: Sequence[Document],
    *,
    threshold: float | None = None,
    llm: Any = None,
    pii_types: tuple[str, ...] = ("email", "credit_card", "ip"),
    collection_name: str = "rag_docs",
    k: int = 4,
    max_retrieval_calls: int = 4,
    enable_active_retrieval: bool = True,
    retrieval_scope: Any = None,
    retrieve_documents: Any = None,
    output_instruction: str | None = None,
    prompt_context: PromptRouteContext | None = None,
) -> GenerationResult:
    agent = get_generation_agent(
        llm=llm,
        pii_types=pii_types,
        collection_name=collection_name,
        k=k,
        max_retrieval_calls=max_retrieval_calls,
        enable_active_retrieval=enable_active_retrieval,
        retrieval_scope=retrieval_scope,
        retrieve_documents=retrieve_documents,
        prompt_context=prompt_context,
    )
    return run_generation_agent(
        agent,
        question,
        documents,
        threshold=threshold,
        retrieval_scope=retrieval_scope,
        output_instruction=output_instruction,
        prompt_context=prompt_context,
    )
