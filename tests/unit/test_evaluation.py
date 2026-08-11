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

    def test_retrieval_scores_rank_aware_context_metrics(self):
        example = EvaluationExample(
            example_id="context",
            question="What happened?",
            answers=("answer",),
            evidence=(
                EvidenceReference(document_id="report", text="first evidence"),
                EvidenceReference(document_id="report", text="second evidence"),
            ),
            answerable=True,
        )
        result = PipelineRunResult(
            environment_id="test",
            pipeline_id="pipeline",
            example_id="context",
            question=example.question,
            generation=GenerationResult(example.question, "answer"),
            initial_retrieval=RetrievalTrace(
                queries=(example.question,),
                documents=(
                    RetrievedDocumentTrace("report", "1", 1, "first evidence"),
                    RetrievedDocumentTrace("noise", "2", 2, "noise"),
                    RetrievedDocumentTrace("report", "3", 3, "second evidence"),
                ),
                latency_seconds=0.1,
            ),
            active_rounds=(),
            total_latency_seconds=0.2,
        )

        metrics = evaluate_retrieval(result, example).initial

        self.assertAlmostEqual(metrics.context_precision, (1.0 + 2 / 3) / 2)
        self.assertEqual(metrics.context_recall, 1.0)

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

    def test_generation_judge_adds_faithfulness_and_relevance(self):
        class StructuredJudge:
            def __init__(self, schema):
                self.schema = schema

            def invoke(self, prompt):
                name = self.schema.__name__
                if name == "AtomicClaimsOutput":
                    return {"claims": [{"claim_id": "c1", "text": "answer"}]}
                if name == "ClaimVerificationOutput":
                    return {
                        "claims": [
                            {
                                "claim_id": "c1",
                                "verdict": "supported",
                                "evidence_chunk_ids": ["1"],
                                "reason": "supported",
                            }
                        ]
                    }
                if name == "RelevanceJudgeOutput":
                    return {"score": 5, "verdict": "pass", "reason": "direct"}
                if name == "CorrectnessJudgeOutput":
                    return {"score": 0.95, "reason": "equivalent"}
                if name == "ContextPrecisionOutput":
                    return {"chunks": [{"chunk_id": "1", "relevant": True, "reason": "useful"}]}
                if name == "CitationSupportOutput":
                    return {
                        "claims": [
                            {
                                "claim_id": "c1",
                                "supported_citation_ids": ["1"],
                                "reason": "supported",
                            }
                        ]
                    }
                if name == "UtilisationOutput":
                    return {"score": 1.0, "verdict": "used", "reason": "improved"}
                raise AssertionError(name)

        class Judge:
            def with_structured_output(self, schema, **kwargs):
                return StructuredJudge(schema)

        example = EvaluationExample(
            example_id="judge",
            question="What happened?",
            answers=("answer",),
            evidence=(),
            answerable=True,
        )
        metrics = evaluate_generation(
            '{"answer":"answer","citations":[{"chunk_id":"1"}]}',
            example,
            context=("supporting context",),
            judge=Judge(),
            baseline_answer="different",
        )

        self.assertEqual(metrics.faithfulness, 1.0)
        self.assertEqual(metrics.answer_relevance, 1.0)
        self.assertEqual(metrics.answer_correctness, 0.95)
        self.assertEqual(metrics.citation_validity, 1.0)
        self.assertEqual(metrics.context_utilisation, 1.0)
        self.assertTrue(metrics.evaluation_complete)
        self.assertTrue(metrics.gate_passed)


if __name__ == "__main__":
    unittest.main()
