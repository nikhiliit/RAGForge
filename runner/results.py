"""Append-only JSONL result storage."""

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Any

from runner.contracts import EvaluatedRun
from reliability import Failure


class JsonlResultStore:
    def __init__(self, path: str | Path, *, include_content: bool = False) -> None:
        self.path = Path(path).expanduser().resolve()
        self.include_content = include_content
        self.index_path = self.path.with_suffix(f"{self.path.suffix}.sqlite3")
        self._initialize_index()

    def _connect(self):
        connection = sqlite3.connect(self.index_path, timeout=30)
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def _initialize_index(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS completed_runs (
                    environment_id TEXT NOT NULL,
                    pipeline_id TEXT NOT NULL,
                    example_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    PRIMARY KEY (environment_id, pipeline_id, example_id)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS result_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            if not self.path.is_file():
                return
            row = connection.execute(
                "SELECT value FROM result_meta WHERE key = 'indexed_bytes'"
            ).fetchone()
            indexed_bytes = int(row[0]) if row else 0
            file_size = self.path.stat().st_size
            if indexed_bytes > file_size:
                connection.execute("DELETE FROM completed_runs")
                indexed_bytes = 0
            with self.path.open("rb") as handle:
                handle.seek(indexed_bytes)
                rows = []
                for line in handle:
                    if not line.strip():
                        continue
                    payload = json.loads(line)
                    rows.append(
                        (
                            str(payload["environment_id"]),
                            str(payload["pipeline_id"]),
                            str(payload["example_id"]),
                            str(payload.get("status", "success")),
                        )
                    )
                connection.executemany(
                    """
                    INSERT OR REPLACE INTO completed_runs
                    (environment_id, pipeline_id, example_id, status)
                    VALUES (?, ?, ?, ?)
                    """,
                    rows,
                )
                connection.execute(
                    """
                    INSERT OR REPLACE INTO result_meta (key, value)
                    VALUES ('indexed_bytes', ?)
                    """,
                    (str(handle.tell()),),
                )

    def _mark_completed(
        self, environment_id: str, pipeline_id: str, example_id: str, status: str
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO completed_runs
                (environment_id, pipeline_id, example_id, status)
                VALUES (?, ?, ?, ?)
                """,
                (environment_id, pipeline_id, example_id, status),
            )
            if self.path.is_file():
                connection.execute(
                    """
                    INSERT OR REPLACE INTO result_meta (key, value)
                    VALUES ('indexed_bytes', ?)
                    """,
                    (str(self.path.stat().st_size),),
                )

    def completed_keys(self) -> set[tuple[str, str, str]]:
        with self._connect() as connection:
            return {
                (str(environment), str(pipeline), str(example))
                for environment, pipeline, example in connection.execute(
                    """
                    SELECT environment_id, pipeline_id, example_id
                    FROM completed_runs
                    """
                )
            }

    def append(self, result: EvaluatedRun) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = asdict(result)
        payload["pipeline_id"] = result.run.pipeline_id
        payload["example_id"] = result.run.example_id
        payload["environment_id"] = result.run.environment_id
        payload["status"] = "success"
        if not self.include_content:
            retrieval = payload["run"]
            traces = [
                retrieval["initial_retrieval"],
                *retrieval["active_rounds"],
            ]
            for trace in traces:
                for document in trace["documents"]:
                    document.pop("content", None)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        self._mark_completed(
            result.run.environment_id,
            result.run.pipeline_id,
            result.run.example_id,
            "success",
        )

    def append_failure(
        self,
        *,
        environment_id: str,
        pipeline_id: str,
        example_id: str,
        dataset_id: str,
        dataset_version: str,
        question: str,
        failure: Failure,
        provenance: dict[str, Any] | None = None,
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "status": "failed",
            "environment_id": environment_id,
            "pipeline_id": pipeline_id,
            "example_id": example_id,
            "dataset_id": dataset_id,
            "dataset_version": dataset_version,
            "question": question,
            "failure": asdict(failure),
            "provenance": provenance or {},
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        self._mark_completed(
            environment_id,
            pipeline_id,
            example_id,
            "failed",
        )
