import unittest
from collections import Counter

from orchestration.contracts import QueryStrategy, SearchMethod
from orchestration.matrix import BASIC_RAG, build_pipeline_matrix


class PipelineMatrixTests(unittest.TestCase):
    def test_matrix_contains_96_unique_pipelines(self):
        pipelines = build_pipeline_matrix()

        self.assertEqual(len(pipelines), 96)
        self.assertEqual(len({item.pipeline_id for item in pipelines}), 96)

    def test_each_query_strategy_has_equal_coverage(self):
        counts = Counter(item.query_strategy for item in build_pipeline_matrix())

        self.assertEqual(set(counts), set(QueryStrategy))
        self.assertEqual(set(counts.values()), {16})

    def test_basic_rag_is_the_minimal_configuration(self):
        self.assertEqual(BASIC_RAG.query_strategy, QueryStrategy.DIRECT)
        self.assertEqual(BASIC_RAG.search_method, SearchMethod.VECTOR)
        self.assertFalse(BASIC_RAG.refine)
        self.assertFalse(BASIC_RAG.rerank)
        self.assertFalse(BASIC_RAG.active_retrieval)


if __name__ == "__main__":
    unittest.main()
