"""Summarize successful and failed ablation JSONL records."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def summarize(path: str | Path) -> dict:
    path = Path(path)
    totals: dict[str, Any] = {"records": 0, "success": 0, "failed": 0}
    pipelines: dict[str, dict[str, float]] = defaultdict(
        lambda: {"runs": 0.0, "latency_seconds": 0.0}
    )
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            totals["records"] += 1
            status = row.get("status", "success")
            totals[status] = totals.get(status, 0) + 1
            if status != "success":
                continue
            item = pipelines[str(row["pipeline_id"])]
            item["runs"] += 1
            item["latency_seconds"] += float(row["run"]["total_latency_seconds"])
            generation = row["generation"]
            for field_name in (
                "faithfulness",
                "answer_relevance",
                "answer_correctness",
                "citation_validity",
                "citation_precision",
                "citation_coverage",
                "semantic_context_precision",
                "semantic_context_recall",
                "context_utilisation",
                "gate_passed",
                "evaluation_complete",
            ):
                value = generation.get(field_name)
                if value is not None:
                    item[f"generation_{field_name}"] = item.get(
                        f"generation_{field_name}", 0.0
                    ) + float(value)
                    item[f"generation_{field_name}_count"] = (
                        item.get(f"generation_{field_name}_count", 0.0) + 1.0
                    )
            benchmark = row.get("benchmark") or {}
            for field_name, value in benchmark.items():
                if value is None:
                    continue
                key = f"benchmark_{field_name}"
                item[key] = item.get(key, 0.0) + float(value)
                item[f"{key}_count"] = item.get(f"{key}_count", 0.0) + 1.0
            for phase in ("initial", "combined"):
                retrieval = row["retrieval"][phase]
                for level in ("document", "page", "evidence_text"):
                    ranking = retrieval.get(level)
                    if ranking is None:
                        continue
                    for metric_name, output_name in (
                        ("hit_at_k", "hit_rate"),
                        ("precision_at_k", "precision"),
                        ("recall_at_k", "recall"),
                        ("reciprocal_rank", "mrr"),
                    ):
                        key = f"{phase}_{level}_{output_name}"
                        item[key] = item.get(key, 0.0) + float(ranking[metric_name])
                        item[f"{key}_count"] = item.get(f"{key}_count", 0.0) + 1.0
                for metric_name in ("context_precision", "context_recall"):
                    value = retrieval.get(metric_name)
                    if value is not None:
                        key = f"{phase}_{metric_name}"
                        item[key] = item.get(key, 0.0) + float(value)
                        item[f"{key}_count"] = item.get(f"{key}_count", 0.0) + 1.0
                item[f"{phase}_joint_document_hit_rate"] = item.get(
                    f"{phase}_joint_document_hit_rate", 0.0
                ) + float(retrieval["joint_document_hit_at_k"])
    ranking = []
    for pipeline_id, item in pipelines.items():
        runs = item["runs"]
        summary = {
            "pipeline_id": pipeline_id,
            "runs": runs,
            "mean_latency_seconds": item["latency_seconds"] / runs,
        }
        for key, value in item.items():
            if key.endswith("_count") or key in {"runs", "latency_seconds"}:
                continue
            count = item.get(f"{key}_count", runs)
            summary[f"mean_{key}"] = value / count
        generation_present = "mean_generation_evaluation_complete" in summary
        gate_thresholds = {
            "mean_generation_faithfulness": 0.9,
            "mean_generation_answer_relevance": 0.8,
            "mean_generation_citation_validity": 1.0,
            "mean_generation_citation_coverage": 0.8,
            "mean_generation_semantic_context_recall": 0.8,
        }
        gate_failures = (
            tuple(
                f"{name}<{minimum:g}"
                for name, minimum in gate_thresholds.items()
                if summary.get(name, 0.0) < minimum
            )
            if generation_present
            else ()
        )
        if generation_present and summary["mean_generation_evaluation_complete"] < 1.0:
            gate_failures += ("generation_evaluation_incomplete",)
        summary["ranking_gate_failures"] = gate_failures
        summary["eligible_for_ranking"] = not gate_failures
        ranking.append(summary)

    def primary_score(item):
        for key in (
            "mean_benchmark_ndcg_at_10",
            "mean_benchmark_numeric_accuracy",
            "mean_benchmark_joint_score",
            "mean_benchmark_alias_accuracy",
            "mean_generation_answer_correctness",
        ):
            if key in item:
                return item[key]
        return -1.0

    totals["pipelines"] = sorted(
        (item for item in ranking if item["eligible_for_ranking"]),
        key=primary_score,
        reverse=True,
    )
    totals["excluded_pipelines"] = sorted(
        (item for item in ranking if not item["eligible_for_ranking"]),
        key=lambda item: str(item["pipeline_id"]),
    )
    return totals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="Limit displayed pipelines; by default show every pipeline",
    )
    args = parser.parse_args()
    summary = summarize(args.results)
    if args.top is not None:
        summary["pipelines"] = summary["pipelines"][: args.top]
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
