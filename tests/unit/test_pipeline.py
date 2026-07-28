"""Unit tests for the executable RAG pipeline.

The pipeline builds its generation agent once and reuses it across
invocations, routing each invocation's follow-up retrieval through a
context variable. These tests run two invocations through one pipeline to
prove the reused agent still gives every invocation its own retrieval
rounds. Pure unit tests: the retriever factory is patched and the LLM is a
scripted BaseChatModel, so no vector store or network is touched.
"""

import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from orchestration.contracts import PipelineConfig, QueryStrategy, SearchMethod
from orchestration.pipeline import RagPipeline
from orchestration.retrieval import RetrievalOptions


class ScriptedToolCallingLLM(BaseChatModel):
    """Emits a scripted sequence of AIMessages, one per model call. Repeats
    the last response if called more times than the script provides."""

    responses: list[AIMessage] = []
    call_count: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        index = min(self.call_count, len(self.responses) - 1)
        response = self.responses[index]
        self.call_count += 1
        return ChatResult(generations=[ChatGeneration(message=response)])

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self


class FakeRetriever:
    def __init__(self, documents):
        self._documents = documents
        self.queries = []

    def invoke(self, query):
        self.queries.append(query)
        return list(self._documents)


def _documents():
    return [
        Document(page_content="chunk-a", metadata={"source_sha256": "s", "chunk_index": 0}),
        Document(page_content="chunk-b", metadata={"source_sha256": "s", "chunk_index": 1}),
    ]


def _pipeline(llm, *, active_retrieval):
    config = PipelineConfig(
        query_strategy=QueryStrategy.DIRECT,
        search_method=SearchMethod.VECTOR,
        refine=False,
        rerank=False,
        active_retrieval=active_retrieval,
    )
    return RagPipeline(config, RetrievalOptions(collection_name="test"), llm=llm)


def _tool_call(query, call_id):
    return AIMessage(
        content="",
        tool_calls=[{"name": "retrieve", "args": {"query": query}, "id": call_id}],
    )


class FixedPipelineTests(unittest.TestCase):
    def test_one_agent_serves_consecutive_invocations(self):
        llm = ScriptedToolCallingLLM(responses=[AIMessage(content="the answer")])
        retriever = FakeRetriever(_documents())

        with patch("orchestration.retrieval.get_retriever", return_value=retriever):
            pipeline = _pipeline(llm, active_retrieval=False)
            first = pipeline.invoke("question one", example_id="e1")
            second = pipeline.invoke("question two", example_id="e2")

        self.assertEqual(first.generation.answer, "the answer")
        self.assertEqual(second.generation.answer, "the answer")
        self.assertEqual(first.initial_retrieval.queries, ("question one",))
        self.assertEqual(second.initial_retrieval.queries, ("question two",))
        self.assertEqual(len(first.initial_retrieval.documents), 2)
        self.assertEqual(first.active_rounds, ())
        self.assertEqual(second.active_rounds, ())


class ActivePipelineTests(unittest.TestCase):
    def test_each_invocation_gets_its_own_follow_up_rounds(self):
        # Invocation one consumes responses 0-1, invocation two responses 2-3:
        # each requests one follow-up retrieval before answering.
        llm = ScriptedToolCallingLLM(
            responses=[
                _tool_call("follow-up-one", "call_1"),
                AIMessage(content="answer one"),
                _tool_call("follow-up-two", "call_2"),
                AIMessage(content="answer two"),
            ]
        )
        retriever = FakeRetriever(_documents())

        with patch("orchestration.retrieval.get_retriever", return_value=retriever):
            pipeline = _pipeline(llm, active_retrieval=True)
            first = pipeline.invoke("question one", example_id="e1")
            second = pipeline.invoke("question two", example_id="e2")

        self.assertEqual(first.generation.answer, "answer one")
        self.assertEqual(len(first.active_rounds), 1)
        self.assertEqual(first.active_rounds[0].queries, ("follow-up-one",))
        self.assertEqual(first.active_rounds[0].round_index, 1)
        self.assertEqual(first.generation.additional_retrieval_calls, 1)

        # If the reused agent leaked invocation state, the second run would
        # either lose its round or continue counting from the first one.
        self.assertEqual(second.generation.answer, "answer two")
        self.assertEqual(len(second.active_rounds), 1)
        self.assertEqual(second.active_rounds[0].queries, ("follow-up-two",))
        self.assertEqual(second.active_rounds[0].round_index, 1)

        self.assertEqual(
            retriever.queries,
            ["question one", "follow-up-one", "question two", "follow-up-two"],
        )


if __name__ == "__main__":
    unittest.main()
