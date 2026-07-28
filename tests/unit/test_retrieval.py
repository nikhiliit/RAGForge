"""Unit tests for the retrieval-stage package: fusion, hybrid, refine,
rerank, and the pipeline tying them together.

Pure unit tests: no live LLM/embedding API calls and no live Postgres/Cohere
connection. Where a real LangChain-compatible object is needed (refine.py's
compressor construction), langchain_core's own FakeListLLM/
DeterministicFakeEmbedding test doubles are used instead of a live model.
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.cross_encoders import BaseCrossEncoder
from langchain_core.documents import Document

import retrieval.fusion as fusion
import retrieval.local_rerank as local_rerank
import retrieval.rerank as rerank
from retrieval.hybrid import HybridRetriever


def _doc(text, **metadata):
    return Document(page_content=text, metadata=metadata)


class FakeRetriever:
    def __init__(self, docs):
        self._docs = docs
        self.calls = []

    def invoke(self, query):
        self.calls.append(query)
        return self._docs


class FusionTests(unittest.TestCase):
    def test_dedups_by_source_and_chunk_index(self):
        shared = _doc("shared chunk", source_sha256="abc", chunk_index=0)
        only_in_first = _doc("first-only", source_sha256="abc", chunk_index=1)

        fused = fusion.reciprocal_rank_fusion([[shared, only_in_first], [shared]])

        self.assertEqual(len(fused), 2)
        self.assertIn(shared, fused)
        self.assertIn(only_in_first, fused)

    def test_falls_back_to_page_content_without_stable_metadata(self):
        first = _doc("same text")
        second = _doc("same text")  # no source/chunk_index metadata at all

        fused = fusion.reciprocal_rank_fusion([[first], [second]])

        self.assertEqual(len(fused), 1)

    def test_a_chunk_ranked_well_across_lists_outranks_a_single_top_rank(self):
        consistent = _doc("consistent", source_sha256="s", chunk_index=0)
        one_hit_top = _doc("one-hit-top", source_sha256="s", chunk_index=1)
        filler = _doc("filler", source_sha256="s", chunk_index=2)

        # consistent: rank 1 in list A, rank 2 in list B.
        # one_hit_top: rank 1 in list C only.
        fused = fusion.reciprocal_rank_fusion(
            [
                [consistent, filler],
                [filler, consistent],
                [one_hit_top],
            ]
        )

        self.assertEqual(fused[0], consistent)


class HybridRetrieverTests(unittest.TestCase):
    def test_invokes_both_retrievers_and_fuses_results(self):
        vector_docs = [
            _doc("v1", source_sha256="a", chunk_index=0),
            _doc("v2", source_sha256="a", chunk_index=1),
        ]
        bm25_docs = [
            _doc("v1", source_sha256="a", chunk_index=0),
            _doc("b2", source_sha256="a", chunk_index=2),
        ]
        vector_retriever = FakeRetriever(vector_docs)
        bm25_retriever = FakeRetriever(bm25_docs)

        hybrid = HybridRetriever(vector_retriever, bm25_retriever)
        results = hybrid.invoke("query")

        self.assertEqual(vector_retriever.calls, ["query"])
        self.assertEqual(bm25_retriever.calls, ["query"])
        # v1 appears in both lists and should be deduplicated to one entry, ranked first.
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].page_content, "v1")


class RerankTests(unittest.TestCase):
    def test_raises_without_api_key(self):
        with (
            patch.dict(os.environ, {"COHERE_API_KEY": ""}),
            self.assertRaises(EnvironmentError),
        ):
            rerank.get_reranker()

    def test_defaults_to_the_cohere_backend(self):
        with patch.dict(os.environ, {"COHERE_API_KEY": ""}):
            os.environ.pop("RERANK_BACKEND", None)
            with self.assertRaises(EnvironmentError):
                rerank.get_reranker()

    def test_local_backend_does_not_require_a_cohere_key(self):
        with (
            patch.dict(os.environ, {"COHERE_API_KEY": ""}),
            patch("retrieval.local_rerank.get_reranker") as fake_get_reranker,
        ):
            fake_get_reranker.return_value = "a-local-reranker"
            result = rerank.get_reranker(top_n=3, backend="local")

        fake_get_reranker.assert_called_once()
        self.assertEqual(result, "a-local-reranker")

    def test_rerank_backend_env_var_switches_the_default(self):
        with (
            patch.dict(os.environ, {"RERANK_BACKEND": "local"}),
            patch("retrieval.local_rerank.get_reranker") as fake_get_reranker,
        ):
            fake_get_reranker.return_value = "a-local-reranker"
            result = rerank.get_reranker()

        fake_get_reranker.assert_called_once()
        self.assertEqual(result, "a-local-reranker")

    def test_unknown_backend_raises(self):
        with self.assertRaises(ValueError):
            rerank.get_reranker(backend="nope")


class LocalRerankTests(unittest.TestCase):
    def setUp(self):
        local_rerank._MODEL_CACHE.clear()

    def test_loads_and_caches_the_model_across_calls(self):
        with (
            patch("retrieval.local_rerank.HuggingFaceCrossEncoder") as fake_cross_encoder,
            patch("retrieval.local_rerank.ScoredCrossEncoderReranker") as fake_reranker_cls,
        ):
            fake_cross_encoder.return_value = SimpleNamespace(client=SimpleNamespace(device="cpu"))
            local_rerank.get_reranker(top_n=3)
            local_rerank.get_reranker(top_n=5)

        fake_cross_encoder.assert_called_once_with(
            model_name=local_rerank.DEFAULT_MODEL, model_kwargs={}
        )
        self.assertEqual(fake_reranker_cls.call_count, 2)
        fake_reranker_cls.assert_any_call(model=fake_cross_encoder.return_value, top_n=3)
        fake_reranker_cls.assert_any_call(model=fake_cross_encoder.return_value, top_n=5)

    def test_rerank_device_env_var_forces_a_specific_device(self):
        with (
            patch.dict(os.environ, {"RERANK_DEVICE": "cuda"}),
            patch("retrieval.local_rerank.HuggingFaceCrossEncoder") as fake_cross_encoder,
            patch("retrieval.local_rerank.ScoredCrossEncoderReranker"),
        ):
            fake_cross_encoder.return_value = SimpleNamespace(
                client=SimpleNamespace(device="cuda:0")
            )
            local_rerank.get_reranker()

        fake_cross_encoder.assert_called_once_with(
            model_name=local_rerank.DEFAULT_MODEL, model_kwargs={"device": "cuda"}
        )

    def test_leaves_device_selection_to_sentence_transformers_by_default(self):
        # No RERANK_DEVICE set -- must not pass a device override, so
        # sentence-transformers' own CUDA > MPS > CPU auto-detection runs.
        with (
            patch("retrieval.local_rerank.HuggingFaceCrossEncoder") as fake_cross_encoder,
            patch("retrieval.local_rerank.ScoredCrossEncoderReranker"),
        ):
            fake_cross_encoder.return_value = SimpleNamespace(
                client=SimpleNamespace(device="mps:0")
            )
            local_rerank.get_reranker()

        fake_cross_encoder.assert_called_once_with(
            model_name=local_rerank.DEFAULT_MODEL, model_kwargs={}
        )

    def test_rerank_delegates_to_compress_documents(self):
        fake_compressor = SimpleNamespace(
            compress_documents=lambda documents, query: [documents[0]]
        )
        with patch.object(local_rerank, "get_reranker", return_value=fake_compressor):
            result = local_rerank.rerank([_doc("a"), _doc("b")], "q")

        self.assertEqual([d.page_content for d in result], ["a"])


class FakeCrossEncoderModel(BaseCrossEncoder):
    def __init__(self, scores):
        self._scores = scores

    def score(self, text_pairs):
        return self._scores


class ScoredCrossEncoderRerankerTests(unittest.TestCase):
    def test_attaches_relevance_score_and_preserves_existing_metadata(self):
        # CohereRerank stamps metadata["relevance_score"]; LangChain's own
        # CrossEncoderReranker doesn't -- this is the fix that makes the two
        # backends actually interchangeable (generation/filtering.py's
        # generation/filtering.py's threshold filter reads that key).
        reranker = local_rerank.ScoredCrossEncoderReranker(
            model=FakeCrossEncoderModel([0.2, 0.9]), top_n=2
        )
        docs = [_doc("low", candidate_id="a"), _doc("high", candidate_id="b")]

        result = reranker.compress_documents(docs, "q")

        self.assertEqual([d.page_content for d in result], ["high", "low"])
        self.assertEqual(result[0].metadata["relevance_score"], 0.9)
        self.assertEqual(result[0].metadata["candidate_id"], "b")

    def test_does_not_mutate_the_original_documents(self):
        reranker = local_rerank.ScoredCrossEncoderReranker(
            model=FakeCrossEncoderModel([0.5]), top_n=1
        )
        original = _doc("only")

        reranker.compress_documents([original], "q")

        self.assertNotIn("relevance_score", original.metadata)


class RefineTests(unittest.TestCase):
    def test_get_refiner_chains_the_expected_compressors_in_order(self):
        from langchain_core.embeddings import DeterministicFakeEmbedding
        from langchain_core.language_models.fake import FakeListLLM

        import retrieval.refine as refine

        llm = FakeListLLM(responses=["YES", "extracted sentence"])
        embedding_model = DeterministicFakeEmbedding(size=8)

        compressor_pipeline = refine.get_refiner(llm=llm, embedding_model=embedding_model)

        transformer_types = [type(t).__name__ for t in compressor_pipeline.transformers]
        self.assertEqual(
            transformer_types, ["EmbeddingsRedundantFilter", "LLMChainFilter", "LLMChainExtractor"]
        )

    def test_custom_filter_prompt_has_a_boolean_parser(self):
        from langchain_core.embeddings import DeterministicFakeEmbedding
        from langchain_core.language_models.fake import FakeListLLM

        import retrieval.refine as refine

        refiner = refine.get_refiner(
            llm=FakeListLLM(responses=["YES", "relevant sentence"]),
            embedding_model=DeterministicFakeEmbedding(size=8),
        )
        result = refiner.compress_documents(
            [_doc("relevant sentence and more")], "what is relevant?"
        )
        self.assertEqual([document.page_content for document in result], ["relevant sentence"])

    def test_all_removed_documents_fail_open_to_original_context(self):
        from langchain_core.embeddings import DeterministicFakeEmbedding
        from langchain_core.language_models.fake import FakeListLLM

        import retrieval.refine as refine

        refiner = refine.get_refiner(
            llm=FakeListLLM(responses=["NO"]),
            embedding_model=DeterministicFakeEmbedding(size=8),
        )
        result = refiner.compress_documents([_doc("keep me if filtering removes everything")], "q")
        self.assertEqual(result[0].page_content, "keep me if filtering removes everything")
        self.assertEqual(result[0].metadata["refinement_fallback"], "all_documents_removed")

    def test_boolean_parser_uses_final_decision_and_fails_open(self):
        import retrieval.refine as refine

        parser = refine.FailOpenBooleanParser()
        self.assertTrue(parser.parse("<think>maybe NO</think> YES"))
        self.assertFalse(parser.parse("Analysis says YES might fit. Final: NO"))
        self.assertTrue(parser.parse("unparseable response"))


if __name__ == "__main__":
    unittest.main()
