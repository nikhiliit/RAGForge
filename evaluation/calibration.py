"""Small human-labelled calibration summaries for automated judges."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt
from pathlib import Path


@dataclass(frozen=True)
class CalibrationLabel:
    example_id: str
    human_score: float
    judge_score: float
    human_pass: bool
    judge_pass: bool


@dataclass(frozen=True)
class CalibrationSummary:
    examples: int
    pass_fail_accuracy: float
    mean_absolute_error: float
    root_mean_squared_error: float


def summarize_calibration(
    labels: Sequence[CalibrationLabel],
) -> CalibrationSummary:
    if not labels:
        raise ValueError("Judge calibration requires at least one human label")
    absolute = [abs(item.human_score - item.judge_score) for item in labels]
    squared = [(item.human_score - item.judge_score) ** 2 for item in labels]
    return CalibrationSummary(
        examples=len(labels),
        pass_fail_accuracy=sum(item.human_pass == item.judge_pass for item in labels) / len(labels),
        mean_absolute_error=sum(absolute) / len(labels),
        root_mean_squared_error=sqrt(sum(squared) / len(labels)),
    )


def load_calibration_labels(path: str | Path) -> tuple[CalibrationLabel, ...]:
    labels = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                labels.append(CalibrationLabel(**json.loads(line)))
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid calibration label at line {line_number}") from exc
    return tuple(labels)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize_calibration(load_calibration_labels(args.labels)).__dict__,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
