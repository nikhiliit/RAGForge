import json
import tempfile
import unittest
from pathlib import Path

from contracts import GenerationResult
from evaluation.contracts import (
    GenerationMetrics,
    RankingMetrics,
    RetrievalEvaluation,
    RetrievalMetrics,
)
from orchestration.contracts import (
    PipelineConfig,
    PipelineRunResult,
    QueryStrategy,
    RetrievalTrace,
    RetrievedDocumentTrace,
    SearchMethod,
)
from runner.contracts import EvaluatedRun
from runner.results import JsonlResultStore


class ResultStoreTests(unittest.TestCase):
    def test_store_is_resumable_and_omits_chunk_content(self):
        ranking = RankingMetrics(1.0, 1.0, 1.0, 1.0)
        retrieval_metrics = RetrievalMetrics(ranking, None, None, 1)
        trace = RetrievalTrace(
            queries=("question",),
            documents=(
                RetrievedDocumentTrace(
                    document_id="report",
                    chunk_id="1",
                    rank=1,
                    content="large evidence content",
                ),
            ),
            latency_seconds=0.1,
        )
        config = PipelineConfig(
            QueryStrategy.DIRECT,
            SearchMethod.VECTOR,
            False,
            False,
            False,
        )
        run = PipelineRunResult(
            environment_id="local",
            pipeline_id=config.pipeline_id,
            example_id="q1",
            question="question",
            generation=GenerationResult("question", "answer"),
            initial_retrieval=trace,
            active_rounds=(),
            total_latency_seconds=0.2,
        )
        evaluated = EvaluatedRun(
            dataset_id="sample",
            dataset_version="1",
            config=config,
            run=run,
            retrieval=RetrievalEvaluation(retrieval_metrics, retrieval_metrics),
            generation=GenerationMetrics(
                faithfulness=0.8,
                answer_relevance=0.9,
                answer_correctness=0.85,
            ),
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            store = JsonlResultStore(path)
            store.append(evaluated)
            row = json.loads(path.read_text(encoding="utf-8"))

            self.assertNotIn(
                "content",
                row["run"]["initial_retrieval"]["documents"][0],
            )
            self.assertEqual(
                store.completed_keys(),
                {("local", config.pipeline_id, "q1")},
            )


if __name__ == "__main__":
    unittest.main()
