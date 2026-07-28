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
        lambda: {"runs": 0.0, "token_f1": 0.0, "latency_seconds": 0.0}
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
            item["token_f1"] += float(row["generation"]["token_f1"])
            item["latency_seconds"] += float(row["run"]["total_latency_seconds"])
    ranking = []
    for pipeline_id, item in pipelines.items():
        runs = item["runs"]
        ranking.append(
            {
                "pipeline_id": pipeline_id,
                "runs": runs,
                "mean_token_f1": item["token_f1"] / runs,
                "mean_latency_seconds": item["latency_seconds"] / runs,
            }
        )
    totals["pipelines"] = sorted(ranking, key=lambda item: item["mean_token_f1"], reverse=True)
    return totals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    summary = summarize(args.results)
    summary["pipelines"] = summary["pipelines"][: args.top]
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
