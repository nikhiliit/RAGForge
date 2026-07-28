"""Unit tests for grounded generation and active retrieval.

Uses langchain_core's own FakeListChatModel -- a real, lightweight
BaseChatModel -- so the actual create_agent/middleware machinery runs for
real, with zero network calls and no live LLM.
"""

import unittest
from unittest.mock import patch

from langchain.agents import create_agent
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from generation.agent import generate_answer, get_generation_agent
from generation.filtering import RelevanceFilterMiddleware, get_security_middleware
from generation.prompts import build_human_message
from generation.tools import make_retrieve_tool


class ScriptedToolCallingLLM(BaseChatModel):
    """Emits a scripted sequence of AIMessages, one per model call. Repeats
    the last response if called more times than the script provides, so it
    can simulate a model that never stops requesting tool calls."""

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


def _invoke_with_middleware(middleware, documents, threshold=None, question="question"):
    llm = FakeListChatModel(responses=["ok"])
    agent = create_agent(model=llm, tools=[], middleware=middleware)
    result = agent.invoke(
        {
            "messages": [build_human_message(question, documents)],
            "question": question,
            "documents": documents,
            "threshold": threshold,
        }
    )
    # The message just before the final AIMessage is what the model actually
    # received, after every middleware has had a chance to modify it.
    return result["messages"][-2].content


class RelevanceFilterMiddlewareTests(unittest.TestCase):
    def test_drops_documents_below_threshold(self):
        low = Document(
            page_content="low-relevance-chunk",
            metadata={"relevance_score": 0.1, "source_sha256": "s", "chunk_index": 0},
        )
        high = Document(
            page_content="high-relevance-chunk",
            metadata={"relevance_score": 0.9, "source_sha256": "s", "chunk_index": 1},
        )

        content = _invoke_with_middleware([RelevanceFilterMiddleware()], [low, high], threshold=0.5)

        self.assertIn("high-relevance-chunk", content)
        self.assertNotIn("low-relevance-chunk", content)

    def test_keeps_documents_with_no_relevance_score(self):
        unscored = Document(
            page_content="unscored-chunk", metadata={"source_sha256": "s", "chunk_index": 0}
        )

        content = _invoke_with_middleware([RelevanceFilterMiddleware()], [unscored], threshold=0.9)

        self.assertIn("unscored-chunk", content)

    def test_deduplicates_by_document_key(self):
        first = Document(
            page_content="duplicated-chunk", metadata={"source_sha256": "s", "chunk_index": 0}
        )
        again = Document(
            page_content="duplicated-chunk", metadata={"source_sha256": "s", "chunk_index": 0}
        )

        content = _invoke_with_middleware([RelevanceFilterMiddleware()], [first, again])

        self.assertEqual(content.count("duplicated-chunk"), 1)

    def test_no_documents_survive_filtering_still_calls_the_model(self):
        low = Document(
            page_content="low",
            metadata={"relevance_score": 0.0, "source_sha256": "s", "chunk_index": 0},
        )

        # Should not raise even though every document gets filtered out.
        content = _invoke_with_middleware([RelevanceFilterMiddleware()], [low], threshold=0.9)
        self.assertIn("question", content)


class SecurityMiddlewareTests(unittest.TestCase):
    def test_redacts_email_in_filtered_context(self):
        doc = Document(
            page_content="contact bob@example.com for details",
            metadata={"source_sha256": "s", "chunk_index": 0},
        )

        content = _invoke_with_middleware(
            [RelevanceFilterMiddleware(), *get_security_middleware(("email",))], [doc]
        )

        self.assertNotIn("bob@example.com", content)
        self.assertIn("REDACTED", content)


class PipelineRunTests(unittest.TestCase):
    def test_returns_the_model_generated_answer(self):
        # FakeListChatModel doesn't implement bind_tools, and run() now
        # always registers a real retrieve tool -- needs a fake that
        # supports bind_tools even when it never intends to call anything.
        llm = ScriptedToolCallingLLM(responses=[AIMessage(content="This is the generated answer.")])
        doc = Document(
            page_content="relevant fact", metadata={"source_sha256": "s", "chunk_index": 0}
        )

        result = generate_answer("What is the fact?", [doc], llm=llm)

        self.assertEqual(result.answer, "This is the generated answer.")
        self.assertEqual(result.question, "What is the fact?")
        self.assertEqual(result.additional_retrieval_calls, 0)

    def test_normalizes_structured_message_content_to_text(self):
        llm = ScriptedToolCallingLLM(
            responses=[
                AIMessage(
                    content=[
                        {"type": "text", "text": "First paragraph."},
                        {"type": "text", "text": "Second paragraph."},
                    ]
                )
            ]
        )

        result = generate_answer(
            "What is the fact?",
            [Document(page_content="fact")],
            llm=llm,
            enable_active_retrieval=False,
        )

        self.assertEqual(result.answer, "First paragraph.\nSecond paragraph.")

    def test_model_can_retrieve_again_before_answering(self):
        doc = Document(
            page_content="initial fact", metadata={"source_sha256": "s", "chunk_index": 0}
        )
        llm = ScriptedToolCallingLLM(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "retrieve", "args": {"query": "follow-up"}, "id": "call_1"}
                    ],
                ),
                AIMessage(content="Final answer using the newly retrieved evidence."),
            ]
        )

        with patch("generation.tools.get_retriever") as get_retriever:
            get_retriever.return_value.invoke.return_value = [
                Document(page_content="follow-up fact", metadata={"source": "extra.txt"})
            ]
            result = generate_answer("What is the fact?", [doc], llm=llm)

        get_retriever.return_value.invoke.assert_called_once_with("follow-up")
        self.assertEqual(result.answer, "Final answer using the newly retrieved evidence.")
        self.assertEqual(result.additional_retrieval_calls, 1)


class ActiveRetrievalToggleTests(unittest.TestCase):
    def test_disabling_active_retrieval_omits_the_retrieve_tool(self):
        llm = ScriptedToolCallingLLM(
            responses=[AIMessage(content="Answer from fixed context only.")]
        )
        doc = Document(
            page_content="fixed context", metadata={"source_sha256": "s", "chunk_index": 0}
        )

        result = generate_answer("What is the fact?", [doc], llm=llm, enable_active_retrieval=False)

        self.assertEqual(result.answer, "Answer from fixed context only.")
        self.assertEqual(result.additional_retrieval_calls, 0)

    def test_get_generation_agent_does_not_build_a_retrieve_tool_when_disabled(self):
        with patch("generation.agent.make_retrieve_tool") as fake_make_tool:
            get_generation_agent(
                llm=FakeListChatModel(responses=["ok"]), enable_active_retrieval=False
            )
        fake_make_tool.assert_not_called()


class RelevanceFilterMiddlewareGuardTests(unittest.TestCase):
    def test_skips_rewrite_once_a_tool_loop_is_underway(self):
        state = {
            "messages": [
                HumanMessage(content="the original question"),
                AIMessage(
                    content="", tool_calls=[{"name": "retrieve", "args": {"query": "x"}, "id": "1"}]
                ),
                ToolMessage(content="tool result", tool_call_id="1"),
            ],
            "documents": [Document(page_content="d")],
            "threshold": None,
        }

        result = RelevanceFilterMiddleware().before_model(state, None)

        self.assertIsNone(result)


class RetrieveToolTests(unittest.TestCase):
    def test_calls_get_retriever_with_configured_collection_and_k(self):
        with patch("generation.tools.get_retriever") as get_retriever:
            get_retriever.return_value.invoke.return_value = [
                Document(page_content="fetched chunk", metadata={"source": "doc.txt"})
            ]
            retrieve_tool = make_retrieve_tool(collection_name="mycol", k=7)
            result = retrieve_tool.invoke({"query": "refined question"})

        get_retriever.assert_called_once_with("mycol", k=7)
        get_retriever.return_value.invoke.assert_called_once_with("refined question")
        self.assertIn("fetched chunk", result)


class ModelCallLimitTests(unittest.TestCase):
    def test_a_model_that_never_stops_calling_tools_still_ends_the_run(self):
        # Always requests a tool call, never produces a final text answer.
        always_calls_tool = AIMessage(
            content="", tool_calls=[{"name": "retrieve", "args": {"query": "again"}, "id": "x"}]
        )
        llm = ScriptedToolCallingLLM(responses=[always_calls_tool])
        doc = Document(
            page_content="initial fact", metadata={"source_sha256": "s", "chunk_index": 0}
        )

        with patch("generation.tools.get_retriever") as get_retriever:
            get_retriever.return_value.invoke.return_value = []
            # Should return (via exit_behavior="end") rather than looping forever or raising.
            result = generate_answer("question", [doc], llm=llm, max_retrieval_calls=2)

        self.assertLessEqual(get_retriever.return_value.invoke.call_count, 2)
        self.assertIsInstance(result.answer, str)


if __name__ == "__main__":
    unittest.main()
