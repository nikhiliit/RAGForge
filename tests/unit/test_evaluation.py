import unittest

from contracts import GenerationResult
from data_sources.contracts import EvaluationExample, EvidenceReference
from evaluation.generation import evaluate_generation
from evaluation.retrieval import evaluate_retrieval
from orchestration.contracts import (
    PipelineRunResult,
    RetrievalTrace,
    RetrievedDocumentTrace,
)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.example = EvaluationExample(
            example_id="q1",
            question="What was revenue?",
            answers=("$10 million",),
            evidence=(
                EvidenceReference(
                    document_id="report",
                    page_number=7,
                    text="Revenue was $10 million.",
                ),
            ),
            answerable=True,
            answer_type="numeric",
            document_ids=("report",),
        )

    def test_retrieval_scores_document_page_and_text(self):
        result = PipelineRunResult(
            environment_id="test",
            pipeline_id="pipeline",
            example_id="q1",
            question=self.example.question,
            generation=GenerationResult(self.example.question, "$10 million"),
            initial_retrieval=RetrievalTrace(
                queries=(self.example.question,),
                documents=(
                    RetrievedDocumentTrace(
                        document_id="other",
                        chunk_id="1",
                        rank=1,
                        content="Unrelated",
                    ),
                    RetrievedDocumentTrace(
                        document_id="report",
                        chunk_id="2",
                        rank=2,
                        content="Revenue was $10 million in 2023.",
                        page_number=7,
                    ),
                ),
                latency_seconds=0.1,
            ),
            active_rounds=(),
            total_latency_seconds=0.2,
        )

        metrics = evaluate_retrieval(result, self.example).initial

        self.assertEqual(metrics.document.hit_at_k, 1.0)
        self.assertEqual(metrics.document.reciprocal_rank, 0.5)
        self.assertEqual(metrics.page.recall_at_k, 1.0)
        self.assertEqual(metrics.evidence_text.recall_at_k, 1.0)

    def test_numeric_generation_accepts_equivalent_number(self):
        metrics = evaluate_generation(
            "The reported revenue was $10.0000 million.",
            self.example,
        )

        self.assertEqual(metrics.numeric_match, 1.0)
        self.assertGreater(metrics.token_f1, 0.4)

    def test_joint_document_hit_requires_every_evidence_document(self):
        example = EvaluationExample(
            example_id="multi",
            question="Compare Alpha and Beta",
            answers=("Alpha",),
            evidence=(
                EvidenceReference(document_id="Alpha", text="Alpha evidence"),
                EvidenceReference(document_id="Beta", text="Beta evidence"),
            ),
            answerable=True,
            document_ids=("Alpha", "Beta"),
        )
        result = PipelineRunResult(
            environment_id="test",
            pipeline_id="pipeline",
            example_id="multi",
            question=example.question,
            generation=GenerationResult(example.question, "Alpha"),
            initial_retrieval=RetrievalTrace(
                queries=(example.question,),
                documents=(
                    RetrievedDocumentTrace(
                        document_id="Alpha",
                        chunk_id="1",
                        rank=1,
                        content="Alpha evidence",
                    ),
                ),
                latency_seconds=0.1,
            ),
            active_rounds=(),
            total_latency_seconds=0.2,
        )

        metrics = evaluate_retrieval(result, example).initial

        self.assertEqual(metrics.document.recall_at_k, 0.5)
        self.assertEqual(metrics.joint_document_hit_at_k, 0.0)


if __name__ == "__main__":
    unittest.main()
