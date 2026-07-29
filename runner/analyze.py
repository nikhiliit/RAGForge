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
            ):
                value = generation.get(field_name)
                if value is not None:
                    item[f"generation_{field_name}"] = item.get(
                        f"generation_{field_name}", 0.0
                    ) + float(value)
                    item[f"generation_{field_name}_count"] = item.get(
                        f"generation_{field_name}_count", 0.0
                    ) + 1.0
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
        ranking.append(summary)
    totals["pipelines"] = sorted(
        ranking,
        key=lambda item: item.get("mean_generation_answer_correctness", -1.0),
        reverse=True,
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
