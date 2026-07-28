"""Resumable orchestration matrix execution."""

from collections.abc import Callable, Iterable

from data_sources.contracts import DatasetEndpoint, EvaluationExample
from evaluation.generation import evaluate_generation
from evaluation.retrieval import evaluate_retrieval
from orchestration.contracts import PipelineConfig
from orchestration.matrix import build_pipeline_matrix
from orchestration.pipeline import RagPipeline
from runner.contracts import AblationSummary, EvaluatedRun
from runner.results import JsonlResultStore
from runner.provenance import build_provenance
from reliability import classify_failure

PipelineFactory = Callable[[PipelineConfig], RagPipeline]


class AblationRunner:
    def __init__(
        self,
        endpoint: DatasetEndpoint,
        pipeline_factory: PipelineFactory,
        result_store: JsonlResultStore,
        *,
        pipelines: Iterable[PipelineConfig] | None = None,
        example_ids: Iterable[str] | None = None,
        provenance: dict | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.pipeline_factory = pipeline_factory
        self.result_store = result_store
        self.pipelines = tuple(pipelines or build_pipeline_matrix())
        self.example_ids = frozenset(example_ids) if example_ids is not None else None
        self.provenance = dict(provenance or {})

    def run(self) -> AblationSummary:
        manifest = self.endpoint.load_manifest()
        examples = tuple(
            example
            for example in manifest.examples
            if self.example_ids is None or example.example_id in self.example_ids
        )
        completed = self.result_store.completed_keys()
        skipped_runs = 0
        completed_runs = 0
        failed_runs = 0
        for config in self.pipelines:
            pipeline = self.pipeline_factory(config)
            for example in examples:
                key = (
                    pipeline.environment_id,
                    config.pipeline_id,
                    example.example_id,
                )
                if key in completed:
                    skipped_runs += 1
                    continue
                try:
                    evaluated = self._invoke(
                        pipeline,
                        example,
                        dataset_id=manifest.dataset_id,
                        dataset_version=manifest.version,
                        provenance=self.provenance
                        or build_provenance(
                            dataset_id=manifest.dataset_id,
                            dataset_version=manifest.version,
                        ),
                    )
                    self.result_store.append(evaluated)
                    completed_runs += 1
                except Exception as exc:
                    failure = classify_failure(exc, stage="pipeline")
                    self.result_store.append_failure(
                        environment_id=pipeline.environment_id,
                        pipeline_id=config.pipeline_id,
                        example_id=example.example_id,
                        dataset_id=manifest.dataset_id,
                        dataset_version=manifest.version,
                        question=example.question,
                        failure=failure,
                        provenance=self.provenance,
                    )
                    failed_runs += 1
        return AblationSummary(
            dataset_id=manifest.dataset_id,
            scheduled_runs=len(self.pipelines) * len(examples),
            skipped_runs=skipped_runs,
            completed_runs=completed_runs,
            failed_runs=failed_runs,
        )

    @staticmethod
    def _invoke(
        pipeline: RagPipeline,
        example: EvaluationExample,
        *,
        dataset_id: str,
        dataset_version: str,
        provenance: dict,
    ) -> EvaluatedRun:
        result = pipeline.invoke(
            example.question,
            example_id=example.example_id,
        )
        return EvaluatedRun(
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            config=pipeline.config,
            run=result,
            retrieval=evaluate_retrieval(result, example),
            generation=evaluate_generation(result.generation.answer, example),
            provenance=provenance,
        )
