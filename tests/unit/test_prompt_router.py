import json
from pathlib import Path

import pytest

from data_sources.contracts import DatasetManifest, EvaluationExample
from evaluation.calibration import (
    CalibrationLabel,
    load_calibration_labels,
    summarize_calibration,
)
from evaluation.context_utilisation import (
    CounterfactualCase,
    run_counterfactual_suite,
)
from prompt_router import (
    DEFAULT_PROMPT_ROUTER,
    PromptRole,
    PromptRouteContext,
    PromptTask,
    resolve_prompt,
)
from runner.ablation import AblationRunner
from runner.analyze import summarize
from runner.results import JsonlResultStore


def test_dataset_routes_are_versioned_and_task_specific():
    kilt = PromptRouteContext(dataset_id="kilt-nq", layer="single_hop")
    finqa = PromptRouteContext(dataset_id="finqa", layer="numerical")

    kilt_generation = resolve_prompt(PromptTask.GENERATION, kilt)
    finqa_generation = resolve_prompt(PromptTask.GENERATION, finqa)
    finqa_decomposition = resolve_prompt(PromptTask.DECOMPOSITION, finqa)

    assert kilt_generation.spec.prompt_id == "kilt_nq.generation.grounded"
    assert "shortest canonical factual answer" in kilt_generation.output_instruction
    assert finqa_generation.spec.prompt_id == "finqa.generation.grounded"
    assert '"program"' in finqa_generation.output_instruction
    assert "table labels" in finqa_decomposition.spec.user_template
    assert finqa_decomposition.role is PromptRole.RETRIEVER
    assert len(finqa_generation.spec.sha256) == 64


def test_router_manifest_contains_independent_evaluator_prompts():
    manifest = DEFAULT_PROMPT_ROUTER.manifest(
        PromptRouteContext(dataset_id="2wikimultihopqa"),
        (
            PromptTask.GENERATION,
            PromptTask.FAITHFULNESS_VERIFY,
            PromptTask.ANSWER_RELEVANCE,
        ),
    )

    assert manifest["generation"]["route"] == "twowiki:generation"
    assert manifest["faithfulness_verify"]["id"] == "evaluator.faithfulness_verify"
    assert manifest["faithfulness_verify"]["sha256"] != manifest["answer_relevance"]["sha256"]


def test_unknown_dataset_uses_layer_route_before_general_fallback():
    route = resolve_prompt(
        PromptTask.GENERATION,
        PromptRouteContext(dataset_id="custom-finance", layer="numerical"),
    )

    assert route.spec.prompt_id == "numerical.generation.grounded"
    assert '"program"' in route.output_instruction


def test_counterfactual_protocol_keeps_cases_isolated():
    class StructuredJudge:
        def invoke(self, prompt):
            return {
                "score": 1.0,
                "verdict": "used",
                "reason": "The answer changed with the controlled evidence.",
            }

    class Judge:
        def with_structured_output(self, schema, **kwargs):
            return StructuredJudge()

    case = CounterfactualCase(
        "c1",
        "Which code?",
        "The code is BLUE-21.",
        "The code is GREEN-34.",
    )
    results = run_counterfactual_suite(
        (case,),
        lambda question, context: context.rsplit(" ", 1)[-1].rstrip("."),
        Judge(),
    )

    assert results[0].original_answer == "BLUE-21"
    assert results[0].counterfactual_answer == "GREEN-34"
    assert results[0].score == 1.0


def test_human_calibration_summary_is_auditable():
    summary = summarize_calibration(
        (
            CalibrationLabel("a", 1.0, 0.9, True, True),
            CalibrationLabel("b", 0.0, 0.4, False, False),
        )
    )

    assert summary.examples == 2
    assert summary.pass_fail_accuracy == 1.0
    assert summary.mean_absolute_error == pytest.approx(0.25)


def test_official_generation_benchmark_fails_closed_without_judge(tmp_path):
    class Endpoint:
        def load_manifest(self):
            return DatasetManifest(
                dataset_id="kilt-nq",
                version="test",
                documents=(),
                examples=(
                    EvaluationExample(
                        example_id="q1",
                        question="Who?",
                        answers=("Ada",),
                        evidence=(),
                        answerable=True,
                    ),
                ),
            )

    runner = AblationRunner(
        Endpoint(),
        lambda config: None,
        JsonlResultStore(tmp_path / "results.jsonl"),
        pipelines=(),
    )

    with pytest.raises(ValueError, match="Generation evaluation is required"):
        runner.run()


def test_counterfactual_fixture_is_valid_jsonl():
    fixture = Path(__file__).parents[2] / "evaluation" / "fixtures" / "counterfactual.jsonl"
    rows = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines()]

    assert len(rows) >= 2
    assert all("fictional" in row["question"].casefold() for row in rows)


def test_calibration_fixture_is_loadable():
    fixture = (
        Path(__file__).parents[2] / "evaluation" / "fixtures" / "judge_calibration.example.jsonl"
    )

    labels = load_calibration_labels(fixture)

    assert len(labels) == 2


def test_incomplete_generation_results_are_excluded_from_ranking(tmp_path):
    ranking = {
        "document": {
            "hit_at_k": 1.0,
            "precision_at_k": 1.0,
            "recall_at_k": 1.0,
            "reciprocal_rank": 1.0,
        }
    }
    row = {
        "status": "success",
        "pipeline_id": "p1",
        "run": {"total_latency_seconds": 1.0},
        "generation": {
            "faithfulness": 1.0,
            "evaluation_complete": False,
            "gate_passed": False,
        },
        "benchmark": {"alias_accuracy": 1.0},
        "retrieval": {
            "initial": {
                **ranking,
                "page": None,
                "evidence_text": None,
                "joint_document_hit_at_k": 1.0,
            },
            "combined": {
                **ranking,
                "page": None,
                "evidence_text": None,
                "joint_document_hit_at_k": 1.0,
            },
        },
    }
    retrieval_only = {
        **row,
        "pipeline_id": "beir",
        "generation": {
            "faithfulness": None,
            "evaluation_complete": None,
            "gate_passed": None,
        },
        "benchmark": {"ndcg_at_10": 0.8},
    }
    path = tmp_path / "results.jsonl"
    path.write_text(
        json.dumps(row) + "\n" + json.dumps(retrieval_only) + "\n",
        encoding="utf-8",
    )

    report = summarize(path)

    assert report["pipelines"][0]["pipeline_id"] == "beir"
    assert report["excluded_pipelines"][0]["pipeline_id"] == "p1"
