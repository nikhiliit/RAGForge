"""Resumable orchestration matrix execution."""

import logging
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any, Protocol

from data_sources.contracts import DatasetEndpoint, EvaluationExample
from evaluation.benchmark import (
    benchmark_spec,
    evaluate_benchmark,
    generation_evaluation_required,
    ranked_retrieval_metrics,
)
from evaluation.contracts import GenerationMetrics
from evaluation.generation import evaluate_generation
from evaluation.retrieval import evaluate_retrieval
from orchestration.contracts import PipelineConfig, PipelineRunResult
from orchestration.matrix import build_pipeline_matrix
from reliability import classify_failure
from runner.contracts import AblationSummary, EvaluatedRun
from runner.provenance import build_provenance
from runner.results import JsonlResultStore
from usage import UsageCounter, track_usage


class ExecutablePipeline(Protocol):
    config: PipelineConfig
    environment_id: str

    def invoke(self, question: str, *, example_id: str) -> PipelineRunResult: ...

    def generate_without_context(self, question: str) -> str: ...


PipelineFactory = Callable[[PipelineConfig], ExecutablePipeline]
logger = logging.getLogger(__name__)


def _compact(value: str, limit: int = 500) -> str:
    value = " ".join(value.split())
    return value if len(value) <= limit else f"{value[: limit - 3]}..."


def _ranking_summary(metrics: Any) -> str:
    return (
        f"hit={metrics.hit_at_k:.3f} "
        f"precision={metrics.precision_at_k:.3f} "
        f"recall={metrics.recall_at_k:.3f} "
        f"mrr={metrics.reciprocal_rank:.3f}"
    )


def _metric_value(value: Any) -> str:
    return "none" if value is None else f"{float(value):.3f}"


def _mean(values: list[Any]) -> float | None:
    numeric = [float(value) for value in values if value is not None]
    return sum(numeric) / len(numeric) if numeric else None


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
        retry_failed: bool = True,
        judge: Any = None,
        require_generation_evaluation: bool = True,
    ) -> None:
        self.endpoint = endpoint
        self.pipeline_factory = pipeline_factory
        self.result_store = result_store
        self.pipelines = tuple(pipelines or build_pipeline_matrix())
        self.example_ids = frozenset(example_ids) if example_ids is not None else None
        self.provenance = dict(provenance or {})
        self.retry_failed = retry_failed
        self.judge = judge
        self.require_generation_evaluation = require_generation_evaluation

    def run(self) -> AblationSummary:
        manifest = self.endpoint.load_manifest()
        if (
            self.require_generation_evaluation
            and generation_evaluation_required(manifest.dataset_id)
            and self.judge is None
        ):
            raise ValueError(
                "Generation evaluation is required for this benchmark; configure "
                "a judge or explicitly select development-without-judge mode."
            )
        examples = tuple(
            example
            for example in manifest.examples
            if self.example_ids is None or example.example_id in self.example_ids
        )
        provenance = self.provenance or build_provenance(
            dataset_id=manifest.dataset_id,
            dataset_version=manifest.version,
        )
        configuration_id = str(provenance.get("configuration_fingerprint", "legacy"))
        completed = self.result_store.resumable_keys(
            dataset_id=manifest.dataset_id,
            dataset_version=manifest.version,
            configuration_id=configuration_id,
            retry_failed=self.retry_failed,
        )
        skipped_runs = 0
        completed_runs = 0
        failed_runs = 0
        total_pipelines = len(self.pipelines)
        total_runs = total_pipelines * len(examples)
        logger.info(
            "ablation_started dataset=%s version=%s pipelines=%d examples=%d total_runs=%d",
            manifest.dataset_id,
            manifest.version,
            total_pipelines,
            len(examples),
            total_runs,
        )
        for pipeline_index, config in enumerate(self.pipelines, start=1):
            pipeline = self.pipeline_factory(config)
            config_runs: list[EvaluatedRun] = []
            logger.info(
                "pipeline_started pipeline=%d/%d pipeline_id=%s environment=%s",
                pipeline_index,
                total_pipelines,
                config.pipeline_id,
                pipeline.environment_id,
            )
            for example_index, example in enumerate(examples, start=1):
                key = (
                    pipeline.environment_id,
                    config.pipeline_id,
                    example.example_id,
                )
                if key in completed:
                    skipped_runs += 1
                    logger.info(
                        "run_skipped pipeline=%d/%d example=%d/%d example_id=%s",
                        pipeline_index,
                        total_pipelines,
                        example_index,
                        len(examples),
                        example.example_id,
                    )
                    continue
                logger.info(
                    "run_started pipeline=%d/%d example=%d/%d example_id=%s question=%s",
                    pipeline_index,
                    total_pipelines,
                    example_index,
                    len(examples),
                    example.example_id,
                    _compact(example.question),
                )
                try:
                    evaluated = self._invoke(
                        pipeline,
                        example,
                        dataset_id=manifest.dataset_id,
                        dataset_version=manifest.version,
                        provenance=provenance,
                        judge=self.judge,
                    )
                    self.result_store.append(evaluated)
                    config_runs.append(evaluated)
                    completed_runs += 1
                    initial = evaluated.retrieval.initial
                    combined = evaluated.retrieval.combined
                    generation = evaluated.generation
                    logger.info(
                        "run_completed pipeline=%d/%d example=%d/%d example_id=%s "
                        "initial_document=(%s) combined_document=(%s) "
                        "initial_context_precision=%s initial_context_recall=%s "
                        "combined_context_precision=%s combined_context_recall=%s "
                        "faithfulness=%s answer_relevance=%s answer_correctness=%s answer=%s",
                        pipeline_index,
                        total_pipelines,
                        example_index,
                        len(examples),
                        example.example_id,
                        _ranking_summary(initial.document),
                        _ranking_summary(combined.document),
                        _metric_value(initial.context_precision),
                        _metric_value(initial.context_recall),
                        _metric_value(combined.context_precision),
                        _metric_value(combined.context_recall),
                        _metric_value(generation.faithfulness),
                        _metric_value(generation.answer_relevance),
                        _metric_value(generation.answer_correctness),
                        _compact(evaluated.run.generation.answer),
                    )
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
                        provenance=provenance,
                        configuration_id=configuration_id,
                    )
                    failed_runs += 1
                    logger.exception(
                        "run_failed pipeline=%d/%d example=%d/%d example_id=%s error=%s",
                        pipeline_index,
                        total_pipelines,
                        example_index,
                        len(examples),
                        example.example_id,
                        exc,
                    )
            config_initial = [item.retrieval.initial for item in config_runs]
            config_combined = [item.retrieval.combined for item in config_runs]
            config_generation = [item.generation for item in config_runs]
            logger.info(
                "config_metrics pipeline=%d/%d pipeline_id=%s runs=%d "
                "initial_hit_rate=%s initial_precision=%s initial_recall=%s initial_mrr=%s "
                "initial_context_precision=%s initial_context_recall=%s "
                "combined_hit_rate=%s combined_precision=%s combined_recall=%s combined_mrr=%s "
                "combined_context_precision=%s combined_context_recall=%s "
                "faithfulness=%s answer_relevance=%s answer_correctness=%s",
                pipeline_index,
                total_pipelines,
                config.pipeline_id,
                len(config_runs),
                _metric_value(_mean([item.document.hit_at_k for item in config_initial])),
                _metric_value(_mean([item.document.precision_at_k for item in config_initial])),
                _metric_value(_mean([item.document.recall_at_k for item in config_initial])),
                _metric_value(_mean([item.document.reciprocal_rank for item in config_initial])),
                _metric_value(_mean([item.context_precision for item in config_initial])),
                _metric_value(_mean([item.context_recall for item in config_initial])),
                _metric_value(_mean([item.document.hit_at_k for item in config_combined])),
                _metric_value(_mean([item.document.precision_at_k for item in config_combined])),
                _metric_value(_mean([item.document.recall_at_k for item in config_combined])),
                _metric_value(_mean([item.document.reciprocal_rank for item in config_combined])),
                _metric_value(_mean([item.context_precision for item in config_combined])),
                _metric_value(_mean([item.context_recall for item in config_combined])),
                _metric_value(_mean([item.faithfulness for item in config_generation])),
                _metric_value(_mean([item.answer_relevance for item in config_generation])),
                _metric_value(_mean([item.answer_correctness for item in config_generation])),
            )
            logger.info(
                "pipeline_finished pipeline=%d/%d pipeline_id=%s completed=%d failed=%d skipped=%d",
                pipeline_index,
                total_pipelines,
                config.pipeline_id,
                completed_runs,
                failed_runs,
                skipped_runs,
            )
        logger.info(
            "ablation_finished dataset=%s scheduled=%d completed=%d failed=%d skipped=%d",
            manifest.dataset_id,
            total_runs,
            completed_runs,
            failed_runs,
            skipped_runs,
        )
        return AblationSummary(
            dataset_id=manifest.dataset_id,
            scheduled_runs=len(self.pipelines) * len(examples),
            skipped_runs=skipped_runs,
            completed_runs=completed_runs,
            failed_runs=failed_runs,
        )

    @staticmethod
    def _invoke(
        pipeline: ExecutablePipeline,
        example: EvaluationExample,
        *,
        dataset_id: str,
        dataset_version: str,
        provenance: dict,
        judge: Any = None,
    ) -> EvaluatedRun:
        result = pipeline.invoke(
            example.question,
            example_id=example.example_id,
        )
        spec = benchmark_spec(dataset_id)
        if spec.retrieval_only:
            relevance = {
                reference.document_id: reference.relevance for reference in example.evidence
            }
            benchmark = ranked_retrieval_metrics(
                (document.document_id for document in result.initial_retrieval.documents),
                relevance,
            )
            return EvaluatedRun(
                dataset_id=dataset_id,
                dataset_version=dataset_version,
                config=pipeline.config,
                run=result,
                retrieval=evaluate_retrieval(result, example),
                generation=GenerationMetrics(),
                benchmark=benchmark,
                provenance=provenance,
            )
        judge_usage = UsageCounter()
        with track_usage(judge_usage):
            baseline_answer = (
                pipeline.generate_without_context(example.question) if judge is not None else None
            )
            generation = evaluate_generation(
                result.generation.answer,
                example,
                benchmark=dataset_id,
                context=tuple(
                    document
                    for trace in (result.initial_retrieval, *result.active_rounds)
                    for document in trace.documents
                ),
                judge=judge,
                baseline_answer=baseline_answer,
            )
        judge_metrics = judge_usage.snapshot()
        if judge_metrics.model_calls:
            usage = result.usage
            estimated_cost = (
                None
                if usage.estimated_cost_usd is None and judge_metrics.estimated_cost_usd is None
                else (usage.estimated_cost_usd or 0.0) + (judge_metrics.estimated_cost_usd or 0.0)
            )
            result = replace(
                result,
                usage=replace(
                    usage,
                    model_calls=usage.model_calls + judge_metrics.model_calls,
                    input_tokens=usage.input_tokens + judge_metrics.input_tokens,
                    output_tokens=usage.output_tokens + judge_metrics.output_tokens,
                    estimated_cost_usd=estimated_cost,
                ),
            )
        benchmark = evaluate_benchmark(
            result.generation.answer,
            example,
            result=result,
        )
        task_score = (
            benchmark.numeric_accuracy
            if benchmark.numeric_accuracy is not None
            else benchmark.alias_accuracy
            if benchmark.alias_accuracy is not None
            else benchmark.exact_match
        )
        if task_score is None or task_score < 1.0:
            failures = (*generation.gate_failures, "task_correctness<1")
            generation = replace(
                generation,
                gate_passed=False,
                gate_failures=tuple(dict.fromkeys(failures)),
            )
        return EvaluatedRun(
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            config=pipeline.config,
            run=result,
            retrieval=evaluate_retrieval(result, example),
            generation=generation,
            benchmark=benchmark,
            provenance=provenance,
        )
