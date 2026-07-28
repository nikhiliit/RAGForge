"""Unit tests for the RAG-types query-transformation techniques.

Pure unit tests: llm and retriever are stubbed, no network calls and no
live LLM/database connection. These techniques only transform the query
and retrieve -- combining results is a later Retrieval-stage concern, so
these tests check that raw per-query results are carried forward untouched.
"""

import unittest
from types import SimpleNamespace

from langchain_core.documents import Document

import rag_types.decomposition as decomposition
import rag_types.direct as direct
import rag_types.hyde as hyde
import rag_types.multi_query as multi_query
import rag_types.rag_fusion as rag_fusion
import rag_types.step_back as step_back
from rag_types.retrieval import retrieve_all
from usage import UsageCounter, track_usage


def _doc(text):
    return Document(page_content=text)


class FakeRetriever:
    """Returns deterministic, query-keyed documents; records call order."""

    def __init__(self, doc_map):
        self.doc_map = doc_map
        self.calls = []

    def invoke(self, query):
        self.calls.append(query)
        return self.doc_map.get(query, [])


class FakeLLM:
    """Stands in for both llm.invoke(...) and
    llm.with_structured_output(Model).invoke(...)."""

    def __init__(self, queries=None, questions=None, text=""):
        self._queries = queries
        self._questions = questions
        self._text = text

    def with_structured_output(self, model, **kwargs):
        outer = self

        class _Structured:
            def invoke(self, prompt):
                if outer._queries is not None:
                    parsed = SimpleNamespace(queries=outer._queries)
                else:
                    parsed = SimpleNamespace(questions=outer._questions)
                if kwargs.get("include_raw"):
                    return {
                        "raw": SimpleNamespace(
                            usage_metadata={"input_tokens": 7, "output_tokens": 3}
                        ),
                        "parsed": parsed,
                        "parsing_error": None,
                    }
                return parsed

        return _Structured()

    def invoke(self, prompt):
        return SimpleNamespace(content=self._text)


class RetrieveAllTests(unittest.TestCase):
    def test_preserves_query_order_despite_concurrency(self):
        retriever = FakeRetriever({f"q{i}": [_doc(f"doc-{i}")] for i in range(5)})
        queries = [f"q{i}" for i in range(5)]
        results = retrieve_all(retriever, queries)
        self.assertEqual([docs[0].page_content for docs in results], [f"doc-{i}" for i in range(5)])

    def test_every_query_is_invoked_exactly_once(self):
        retriever = FakeRetriever({"a": [], "b": [], "c": []})
        retrieve_all(retriever, ["a", "b", "c"])
        self.assertEqual(sorted(retriever.calls), ["a", "b", "c"])

    def test_single_query_does_not_error_on_worker_count(self):
        retriever = FakeRetriever({"only": [_doc("d")]})
        results = retrieve_all(retriever, ["only"])
        self.assertEqual(len(results), 1)


class MultiQueryRunTests(unittest.TestCase):
    def test_records_usage_from_the_raw_structured_output_message(self):
        counter = UsageCounter()
        with track_usage(counter):
            queries = multi_query.generate_queries("original", FakeLLM(queries=["v1"]))

        self.assertEqual(queries, ["v1"])
        usage = counter.snapshot()
        self.assertEqual(usage.model_calls, 1)
        self.assertEqual(usage.input_tokens, 7)
        self.assertEqual(usage.output_tokens, 3)

    def test_carries_forward_raw_per_query_results_uncombined(self):
        llm = FakeLLM(queries=["v1", "v2"])
        retriever = FakeRetriever(
            {
                "original": [_doc("o1"), _doc("dup")],
                "v1": [_doc("v1-doc"), _doc("dup")],
                "v2": [_doc("v2-doc")],
            }
        )
        result = multi_query.run("original", llm, retriever)

        self.assertEqual(result["queries"], ["original", "v1", "v2"])
        self.assertEqual(result["generated_queries"], ["v1", "v2"])
        # No dedup: "dup" appears in two of the three lists and must survive both.
        self.assertEqual(len(result["retrieved"]), 3)
        self.assertEqual([d.page_content for d in result["retrieved"][0]], ["o1", "dup"])
        self.assertEqual([d.page_content for d in result["retrieved"][1]], ["v1-doc", "dup"])


class RagFusionRunTests(unittest.TestCase):
    def test_carries_forward_raw_per_query_results_uncombined(self):
        llm = FakeLLM(queries=["v1"])
        retriever = FakeRetriever(
            {
                "original": [_doc("common")],
                "v1": [_doc("common"), _doc("only-in-v1")],
            }
        )
        result = rag_fusion.run("original", llm, retriever)

        self.assertEqual(result["queries"], ["original", "v1"])
        self.assertEqual(len(result["retrieved"]), 2)
        self.assertEqual([d.page_content for d in result["retrieved"][1]], ["common", "only-in-v1"])

    def test_also_returns_a_fused_deduplicated_ranking(self):
        llm = FakeLLM(queries=["v1"])
        retriever = FakeRetriever(
            {
                "original": [_doc("common")],
                "v1": [_doc("common"), _doc("only-in-v1")],
            }
        )
        result = rag_fusion.run("original", llm, retriever)

        # "common" appears in both lists (rank 1 in each) and should be
        # deduplicated to a single entry, ranked ahead of the chunk that
        # only ever appeared once.
        fused_content = [d.page_content for d in result["fused"]]
        self.assertEqual(fused_content, ["common", "only-in-v1"])


class DecompositionRunTests(unittest.TestCase):
    def test_falls_back_to_original_question_when_no_sub_questions(self):
        llm = FakeLLM(questions=[])
        retriever = FakeRetriever({"original": [_doc("o1")]})
        result = decomposition.run("original", llm, retriever)
        self.assertEqual(result["sub_questions"], ["original"])
        self.assertEqual(result["queries"], ["original"])
        self.assertEqual(len(result["retrieved"]), 1)

    def test_retrieves_each_sub_question_independently_and_uncombined(self):
        llm = FakeLLM(questions=["sub1", "sub2"])
        retriever = FakeRetriever({"sub1": [_doc("d1")], "sub2": [_doc("d2")]})
        result = decomposition.run("original", llm, retriever)
        self.assertEqual(sorted(retriever.calls), ["sub1", "sub2"])
        self.assertEqual(len(result["retrieved"]), 2)
        self.assertEqual(result["retrieved"][0][0].page_content, "d1")
        self.assertEqual(result["retrieved"][1][0].page_content, "d2")


class HydeRunTests(unittest.TestCase):
    def test_falls_back_to_original_question_when_hypothetical_is_empty(self):
        llm = FakeLLM(text="   ")
        retriever = FakeRetriever({"original": [_doc("o1")]})
        result = hyde.run("original", llm, retriever)
        self.assertEqual(result["hypothetical_document"], "original")
        self.assertEqual(result["queries"], ["original"])
        self.assertEqual(len(result["retrieved"]), 1)

    def test_uses_generated_hypothetical_document_when_non_empty(self):
        llm = FakeLLM(text="a plausible passage")
        retriever = FakeRetriever({"a plausible passage": [_doc("o1")]})
        result = hyde.run("original", llm, retriever)
        self.assertEqual(result["hypothetical_document"], "a plausible passage")
        self.assertEqual(retriever.calls, ["a plausible passage"])


class DirectRunTests(unittest.TestCase):
    def test_retrieves_with_the_original_question_unchanged(self):
        retriever = FakeRetriever({"original": [_doc("o1"), _doc("o2")]})
        result = direct.run("original", FakeLLM(), retriever)
        self.assertEqual(result["queries"], ["original"])
        self.assertEqual(retriever.calls, ["original"])
        self.assertEqual([d.page_content for d in result["retrieved"][0]], ["o1", "o2"])


class StepBackRunTests(unittest.TestCase):
    def test_retrieves_both_original_and_step_back_question_uncombined(self):
        llm = FakeLLM(text="broader question")
        retriever = FakeRetriever(
            {
                "original": [_doc("o1")],
                "broader question": [_doc("b1")],
            }
        )
        result = step_back.run("original", llm, retriever)
        self.assertEqual(result["queries"], ["original", "broader question"])
        self.assertEqual(len(result["retrieved"]), 2)
        self.assertEqual(result["retrieved"][0][0].page_content, "o1")
        self.assertEqual(result["retrieved"][1][0].page_content, "b1")

    def test_falls_back_to_original_question_when_step_back_is_empty(self):
        llm = FakeLLM(text="")
        retriever = FakeRetriever({"original": [_doc("o1")]})
        result = step_back.run("original", llm, retriever)
        self.assertEqual(result["step_back_question"], "original")


if __name__ == "__main__":
    unittest.main()
