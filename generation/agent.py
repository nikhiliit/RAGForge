"""Grounded generation with optional active retrieval."""

import os
from typing import Any, Sequence

from contracts import GenerationResult
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.documents import Document

from generation.filtering import RelevanceFilterMiddleware, get_security_middleware
from generation.prompts import build_human_message
from generation.tools import make_retrieve_tool, make_retrieve_tool_from_callable
from models.llm import get_llm
from prompting import get_prompt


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
    system_prompt = get_prompt("generation").system_template
    return create_agent(model=llm, tools=tools, system_prompt=system_prompt, middleware=middleware)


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
    )
    result = agent.invoke({
        "messages": [build_human_message(
            question, documents, retrieval_scope=retrieval_scope,
        )],
        "question": question,
        "documents": documents,
        "threshold": threshold,
        "retrieval_scope": retrieval_scope,
    })
    model_messages = [
        message
        for message in result["messages"]
        if type(message).__name__ == "AIMessage"
    ]
    additional_retrieval_calls = sum(
        len(getattr(message, "tool_calls", ()) or ())
        for message in model_messages
    )
    input_tokens = 0
    output_tokens = 0
    for message in model_messages:
        usage = getattr(message, "usage_metadata", None) or {}
        input_tokens += int(usage.get("input_tokens", 0) or 0)
        output_tokens += int(usage.get("output_tokens", 0) or 0)
    input_rate = os.getenv("RAG_INPUT_COST_PER_1M_TOKENS")
    output_rate = os.getenv("RAG_OUTPUT_COST_PER_1M_TOKENS")
    estimated_cost = None
    if input_rate is not None and output_rate is not None:
        estimated_cost = (
            input_tokens * float(input_rate) + output_tokens * float(output_rate)
        ) / 1_000_000
    return GenerationResult(
        question=question,
        answer=result["messages"][-1].content,
        additional_retrieval_calls=additional_retrieval_calls,
        model_calls=len(model_messages),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost_usd=estimated_cost,
        metadata={"usage_source": "model_message_usage_metadata"},
    )
