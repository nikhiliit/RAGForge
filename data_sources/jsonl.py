"""Canonical JSONL dataset endpoint."""

import json
from pathlib import Path
from typing import Any

from data_sources.contracts import (
    DatasetManifest,
    EvaluationExample,
    EvidenceReference,
    SourceDocument,
)


class JsonlDatasetEndpoint:
    def __init__(
        self,
        *,
        dataset_id: str,
        version: str,
        documents_uri: str | Path,
        examples_uri: str | Path,
    ) -> None:
        self.dataset_id = dataset_id
        self.version = version
        self.documents_path = Path(documents_uri).expanduser().resolve()
        self.examples_path = Path(examples_uri).expanduser().resolve()
        self._manifest: DatasetManifest | None = None

    def load_manifest(self) -> DatasetManifest:
        if self._manifest is not None:
            return self._manifest
        documents = tuple(
            self._source_document(row) for row in self._read_jsonl(self.documents_path)
        )
        examples = tuple(
            self._example(row) for row in self._read_jsonl(self.examples_path)
        )
        self._manifest = DatasetManifest(
            dataset_id=self.dataset_id,
            version=self.version,
            documents=documents,
            examples=examples,
        )
        return self._manifest

    def _source_document(self, row: dict[str, Any]) -> SourceDocument:
        uri = Path(row["uri"])
        if not uri.is_absolute():
            uri = (self.documents_path.parent / uri).resolve()
        return SourceDocument(
            document_id=str(row["document_id"]),
            uri=str(uri),
            display_name=str(row.get("display_name") or row["document_id"]),
            media_type=str(row.get("media_type") or "application/octet-stream"),
            checksum=row.get("checksum"),
            attributes=dict(row.get("attributes") or {}),
        )

    @staticmethod
    def _example(row: dict[str, Any]) -> EvaluationExample:
        evidence = tuple(
            EvidenceReference(
                document_id=str(item["document_id"]),
                text=item.get("text"),
                page_number=item.get("page_number"),
                section=item.get("section"),
                start_offset=item.get("start_offset"),
                end_offset=item.get("end_offset"),
            )
            for item in row.get("evidence", ())
        )
        return EvaluationExample(
            example_id=str(row["example_id"]),
            question=str(row["question"]),
            answers=tuple(str(answer) for answer in row.get("answers", ())),
            evidence=evidence,
            answerable=bool(row.get("answerable", True)),
            answer_type=row.get("answer_type"),
            document_ids=tuple(str(value) for value in row.get("document_ids", ())),
            attributes=dict(row.get("attributes") or {}),
        )

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = []
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
        return rows
