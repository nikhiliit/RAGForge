import json
from pathlib import Path

from contracts import GenerationResult
from data_sources.beir import BeirEndpoint
from data_sources.contracts import EvaluationExample
from data_sources.finqa import FinQaEndpoint
from data_sources.kilt import KiltNaturalQuestionsEndpoint
from data_sources.twowiki import TwoWikiEndpoint
from evaluation.benchmark import (
    alias_accuracy,
    evaluate_benchmark,
    numeric_accuracy,
    ranked_retrieval_metrics,
)
from orchestration.contracts import (
    PipelineConfig,
    PipelineRunResult,
    QueryStrategy,
    RetrievalTrace,
    RetrievedDocumentTrace,
    SearchMethod,
)
from orchestration.matrix import build_retrieval_matrix
from runner.ablation import AblationRunner
from runner.results import JsonlResultStore


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_beir_adapter_and_ranked_metrics(tmp_path):
    root = tmp_path / "scifact"
    _write_jsonl(
        root / "corpus.jsonl",
        [
            {"_id": "d1", "title": "Alpha", "text": "Relevant evidence."},
            {"_id": "d2", "title": "Beta", "text": "Other evidence."},
        ],
    )
    _write_jsonl(root / "queries.jsonl", [{"_id": "q1", "text": "claim"}])
    (root / "qrels").mkdir()
    (root / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t2\n",
        encoding="utf-8",
    )
    endpoint = BeirEndpoint(root, root / "documents")
    preparation = endpoint.materialize()
    manifest = endpoint.load_manifest()

    assert preparation.documents == 2
    assert manifest.dataset_id == "beir-scifact"
    assert manifest.examples[0].evidence[0].relevance == 2
    metrics = ranked_retrieval_metrics(["d2", "d1"], {"d1": 2})
    assert metrics.recall_at_10 == 1.0
    assert metrics.mrr_at_10 == 0.5
    assert 0.0 < metrics.ndcg_at_10 < 1.0


def test_kilt_nq_adapter_preserves_provenance(tmp_path):
    dataset = tmp_path / "nq.jsonl"
    knowledge = tmp_path / "knowledge.jsonl"
    _write_jsonl(
        dataset,
        [
            {
                "id": "q1",
                "input": "Who?",
                "output": [
                    {
                        "answer": "Ada Lovelace",
                        "provenance": [
                            {
                                "wikipedia_id": 12,
                                "title": "Ada Lovelace",
                                "start_paragraph_id": 0,
                                "end_paragraph_id": 0,
                            }
                        ],
                    }
                ],
            }
        ],
    )
    _write_jsonl(
        knowledge,
        [
            {
                "wikipedia_id": 12,
                "wikipedia_title": "Ada Lovelace",
                "text": ["Ada Lovelace was a mathematician."],
            },
            {
                "wikipedia_id": 13,
                "wikipedia_title": "Noise",
                "text": ["Noise."],
            },
        ],
    )
    endpoint = KiltNaturalQuestionsEndpoint(
        dataset,
        knowledge,
        tmp_path / "documents",
        corpus_scope="provenance",
    )
    manifest = endpoint.load_manifest()

    assert len(manifest.documents) == 1
    assert manifest.examples[0].answers == ("Ada Lovelace",)
    assert manifest.examples[0].evidence[0].paragraph_id == 0
    assert manifest.examples[0].attributes["corpus_scope"] == "provenance"


def test_twowiki_adapter_preserves_supporting_facts_and_path(tmp_path):
    dataset = tmp_path / "dev.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "_id": "q1",
                    "question": "Where was the author born?",
                    "answer": "London",
                    "type": "bridge_comparison",
                    "context": [
                        ["Book", ["The author was Ada."]],
                        ["Ada", ["Ada was born in London."]],
                    ],
                    "supporting_facts": [["Book", 0], ["Ada", 0]],
                    "evidences": [["Book", "author", "Ada"], ["Ada", "born", "London"]],
                }
            ]
        ),
        encoding="utf-8",
    )
    endpoint = TwoWikiEndpoint(dataset, tmp_path / "documents")
    endpoint.materialize()
    example = endpoint.load_manifest().examples[0]

    assert example.document_ids == ("Book", "Ada")
    assert example.evidence[1].text == "Ada was born in London."
    assert len(example.reasoning_steps) == 2


def test_finqa_adapter_and_numeric_normalization(tmp_path):
    dataset = tmp_path / "dev.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "id": "report-1",
                    "pre_text": ["Revenue rose."],
                    "table": [["Year", "Revenue"], ["2023", "125"]],
                    "post_text": ["This was a 12.5% increase."],
                    "qa": {
                        "question": "What was the percentage increase?",
                        "answer": "12.5%",
                        "exe_ans": 12.5,
                        "program": "divide(125, 1000), multiply(#0, 100)",
                        "gold_inds": {"post_text_0": "This was a 12.5% increase."},
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    endpoint = FinQaEndpoint(dataset, tmp_path / "documents")
    endpoint.materialize()
    example = endpoint.load_manifest().examples[0]

    assert example.answer_type == "numeric"
    assert example.expected_unit == "percent"
    assert len(example.program) == 2
    assert numeric_accuracy("12.5", example.answers, unit="percent") == 1.0
    prediction = json.dumps(
        {
            "answer": "12.5",
            "program": ["divide(125, 1000)", "multiply(#0, 100)"],
        }
    )
    metrics = evaluate_benchmark(prediction, example)
    assert metrics.numeric_accuracy == 1.0
    assert metrics.program_exact_match == 1.0
    assert metrics.program_execution_accuracy == 1.0


def test_deterministic_evaluation_extracts_structured_answer_and_path():
    item = EvaluationExample(
        example_id="q1",
        question="Who?",
        answers=("Ada Lovelace",),
        evidence=(),
        answerable=True,
        document_ids=("first", "second"),
    )
    result = PipelineRunResult(
        environment_id="test",
        pipeline_id="test",
        example_id="q1",
        question="Who?",
        generation=GenerationResult("Who?", '{"answer":"Ada Lovelace","abstained":false}'),
        initial_retrieval=RetrievalTrace(
            queries=("Who?",),
            documents=(
                RetrievedDocumentTrace("first", "1", 1, ""),
                RetrievedDocumentTrace("second", "2", 2, ""),
            ),
            latency_seconds=0.1,
        ),
        active_rounds=(),
        total_latency_seconds=0.1,
    )
    metrics = evaluate_benchmark(result.generation.answer, item, result=result)

    assert metrics.exact_match == 1.0
    assert metrics.alias_accuracy == 1.0
    assert metrics.evidence_path_accuracy == 1.0
    assert metrics.joint_score == 1.0


def test_alias_accuracy_does_not_match_answer_inside_explanatory_prose():
    assert (
        alias_accuracy(
            "The evidence mentions London, but the answer is Paris.",
            ("London",),
        )
        == 0.0
    )


def test_retrieval_matrix_contains_only_retrieval_stages():
    pipelines = build_retrieval_matrix()

    assert len(pipelines) == 24
    assert all(not item.refine for item in pipelines)
    assert all(not item.active_retrieval for item in pipelines)


def test_beir_runner_persists_retrieval_only_metrics(tmp_path):
    root = tmp_path / "scifact"
    _write_jsonl(
        root / "corpus.jsonl",
        [{"_id": "d1", "title": "Alpha", "text": "Relevant evidence."}],
    )
    _write_jsonl(root / "queries.jsonl", [{"_id": "q1", "text": "claim"}])
    (root / "qrels").mkdir()
    (root / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\n",
        encoding="utf-8",
    )
    endpoint = BeirEndpoint(root, root / "documents")
    endpoint.materialize()
    config = PipelineConfig(
        QueryStrategy.DIRECT,
        SearchMethod.VECTOR,
        False,
        False,
        False,
    )

    class Pipeline:
        environment_id = "test"

        def __init__(self):
            self.config = config

        def invoke(self, question, *, example_id):
            trace = RetrievalTrace(
                queries=(question,),
                documents=(RetrievedDocumentTrace("d1", "1", 1, "Relevant evidence."),),
                latency_seconds=0.01,
            )
            return PipelineRunResult(
                environment_id=self.environment_id,
                pipeline_id=config.pipeline_id,
                example_id=example_id,
                question=question,
                generation=GenerationResult(question, ""),
                initial_retrieval=trace,
                active_rounds=(),
                total_latency_seconds=0.01,
            )

    store = JsonlResultStore(tmp_path / "results.jsonl")
    summary = AblationRunner(
        endpoint,
        lambda _: Pipeline(),
        store,
        pipelines=(config,),
    ).run()
    row = json.loads(store.path.read_text(encoding="utf-8"))

    assert summary.completed_runs == 1
    assert row["benchmark"]["ndcg_at_10"] == 1.0
    assert row["generation"]["answer_correctness"] is None
