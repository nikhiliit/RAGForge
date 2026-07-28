import json

from data_sources.contracts import DatasetManifest, EvaluationExample
from orchestration.contracts import PipelineConfig, QueryStrategy, SearchMethod
from runner.ablation import AblationRunner
from runner.results import JsonlResultStore


class Endpoint:
    def load_manifest(self):
        return DatasetManifest(
            dataset_id="sample",
            version="1",
            documents=(),
            examples=(
                EvaluationExample(
                    example_id="one",
                    question="first",
                    answers=("a",),
                    evidence=(),
                    answerable=True,
                ),
                EvaluationExample(
                    example_id="two",
                    question="second",
                    answers=("b",),
                    evidence=(),
                    answerable=True,
                ),
            ),
        )


def test_ablation_persists_each_failure_and_continues(tmp_path):
    config = PipelineConfig(
        QueryStrategy.DIRECT,
        SearchMethod.VECTOR,
        False,
        False,
        False,
    )

    class FailingPipeline:
        environment_id = "test"

        def __init__(self):
            self.config = config

        def invoke(self, question, *, example_id):
            raise TimeoutError(f"failed {example_id}")

    store = JsonlResultStore(tmp_path / "results.jsonl")
    summary = AblationRunner(
        Endpoint(),
        lambda _: FailingPipeline(),
        store,
        pipelines=(config,),
    ).run()

    rows = [
        json.loads(line)
        for line in store.path.read_text(encoding="utf-8").splitlines()
    ]
    assert summary.failed_runs == 2
    assert summary.completed_runs == 0
    assert [row["example_id"] for row in rows] == ["one", "two"]
    assert all(row["status"] == "failed" for row in rows)
    assert all(row["failure"]["category"] == "timeout" for row in rows)
