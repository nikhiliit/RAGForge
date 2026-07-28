"""Append-only JSONL result storage."""

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Any

from reliability import Failure
from runner.contracts import EvaluatedRun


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
                CREATE TABLE IF NOT EXISTS run_state (
                    dataset_id TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    configuration_id TEXT NOT NULL,
                    environment_id TEXT NOT NULL,
                    pipeline_id TEXT NOT NULL,
                    example_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    retryable INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (
                        dataset_id,
                        dataset_version,
                        configuration_id,
                        environment_id,
                        pipeline_id,
                        example_id
                    )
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
            schema_row = connection.execute(
                "SELECT value FROM result_meta WHERE key = 'run_state_schema'"
            ).fetchone()
            if not schema_row or schema_row[0] != "2":
                connection.execute("DELETE FROM run_state")
                connection.execute(
                    """
                    INSERT OR REPLACE INTO result_meta (key, value)
                    VALUES ('run_state_schema', '2')
                    """
                )
                connection.execute(
                    """
                    INSERT OR REPLACE INTO result_meta (key, value)
                    VALUES ('indexed_bytes', '0')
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
                connection.execute("DELETE FROM run_state")
                indexed_bytes = 0
            with self.path.open("rb") as handle:
                handle.seek(indexed_bytes)
                rows = []
                for line in handle:
                    if not line.strip():
                        continue
                    payload = json.loads(line)
                    provenance = payload.get("provenance") or {}
                    failure = payload.get("failure") or {}
                    rows.append(
                        (
                            str(payload.get("dataset_id", "")),
                            str(payload.get("dataset_version", "")),
                            str(
                                payload.get("configuration_id")
                                or provenance.get("configuration_fingerprint")
                                or "legacy"
                            ),
                            str(payload["environment_id"]),
                            str(payload["pipeline_id"]),
                            str(payload["example_id"]),
                            str(payload.get("status", "success")),
                            int(bool(failure.get("retryable", False))),
                        )
                    )
                connection.executemany(
                    """
                    INSERT OR REPLACE INTO run_state
                    (
                        dataset_id,
                        dataset_version,
                        configuration_id,
                        environment_id,
                        pipeline_id,
                        example_id,
                        status,
                        retryable
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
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
        self,
        *,
        dataset_id: str,
        dataset_version: str,
        configuration_id: str,
        environment_id: str,
        pipeline_id: str,
        example_id: str,
        status: str,
        retryable: bool = False,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO run_state
                (
                    dataset_id,
                    dataset_version,
                    configuration_id,
                    environment_id,
                    pipeline_id,
                    example_id,
                    status,
                    retryable
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    dataset_version,
                    configuration_id,
                    environment_id,
                    pipeline_id,
                    example_id,
                    status,
                    int(retryable),
                ),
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
        """Return successful legacy three-part keys for compatibility."""
        with self._connect() as connection:
            return {
                (str(environment), str(pipeline), str(example))
                for environment, pipeline, example in connection.execute(
                    """
                    SELECT environment_id, pipeline_id, example_id
                    FROM run_state
                    WHERE status = 'success'
                    """
                )
            }

    def resumable_keys(
        self,
        *,
        dataset_id: str,
        dataset_version: str,
        configuration_id: str,
        retry_failed: bool = True,
    ) -> set[tuple[str, str, str]]:
        """Return runs that should be skipped under the selected retry policy.

        Successful runs are always skipped. Non-retryable failures are terminal.
        Retryable failures are omitted from this set by default so the next
        invocation tries them again.
        """
        statuses = ("success", "failed") if not retry_failed else ("success",)
        clauses = ["status = ?"] * len(statuses)
        parameters: list[Any] = [
            dataset_id,
            dataset_version,
            configuration_id,
            *statuses,
        ]
        status_sql = " OR ".join(clauses)
        if retry_failed:
            status_sql = f"({status_sql}) OR (status = 'failed' AND retryable = 0)"
        with self._connect() as connection:
            return {
                (str(environment), str(pipeline), str(example))
                for environment, pipeline, example in connection.execute(
                    f"""
                    SELECT environment_id, pipeline_id, example_id
                    FROM run_state
                    WHERE dataset_id = ?
                      AND dataset_version = ?
                      AND configuration_id = ?
                      AND ({status_sql})
                    """,
                    parameters,
                )
            }

    def append(self, result: EvaluatedRun) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = asdict(result)
        payload["pipeline_id"] = result.run.pipeline_id
        payload["example_id"] = result.run.example_id
        payload["environment_id"] = result.run.environment_id
        payload["status"] = "success"
        configuration_id = str(result.provenance.get("configuration_fingerprint", "legacy"))
        payload["configuration_id"] = configuration_id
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
            dataset_id=result.dataset_id,
            dataset_version=result.dataset_version,
            configuration_id=configuration_id,
            environment_id=result.run.environment_id,
            pipeline_id=result.run.pipeline_id,
            example_id=result.run.example_id,
            status="success",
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
        configuration_id: str = "legacy",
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
            "configuration_id": configuration_id,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        self._mark_completed(
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            configuration_id=configuration_id,
            environment_id=environment_id,
            pipeline_id=pipeline_id,
            example_id=example_id,
            status="failed",
            retryable=failure.retryable,
        )
