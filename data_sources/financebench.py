"""FinanceBench to canonical dataset mapping."""

import json
import re
from pathlib import Path
from typing import Any

from data_sources.contracts import (
    DatasetManifest,
    EvaluationExample,
    EvidenceReference,
    SourceDocument,
)

_NUMBER_PATTERN = re.compile(r"\d")


class FinanceBenchEndpoint:
    def __init__(
        self,
        questions_uri: str | Path,
        pdf_directory: str | Path,
        *,
        version: str = "public",
    ) -> None:
        self.questions_path = Path(questions_uri).expanduser().resolve()
        self.pdf_directory = Path(pdf_directory).expanduser().resolve()
        self.version = version
        self._manifest: DatasetManifest | None = None

    def load_manifest(self) -> DatasetManifest:
        if self._manifest is not None:
            return self._manifest
        rows = self._read_rows(self.questions_path)
        examples = tuple(self._example(row) for row in rows)
        document_ids = {
            document_id
            for example in examples
            for document_id in example.document_ids
        }
        documents = tuple(
            self._document(document_id) for document_id in sorted(document_ids)
        )
        self._manifest = DatasetManifest(
            dataset_id="financebench",
            version=self.version,
            documents=documents,
            examples=examples,
        )
        return self._manifest

    def _document(self, document_id: str) -> SourceDocument:
        filename = (
            document_id
            if Path(document_id).suffix.casefold() == ".pdf"
            else f"{document_id}.pdf"
        )
        return SourceDocument(
            document_id=document_id,
            uri=str((self.pdf_directory / filename).resolve()),
            display_name=document_id,
            media_type="application/pdf",
        )

    @staticmethod
    def _example(row: dict[str, Any]) -> EvaluationExample:
        evidence_rows = row.get("evidence") or ()
        if isinstance(evidence_rows, dict):
            evidence_rows = (evidence_rows,)
        evidence = tuple(
            EvidenceReference(
                document_id=str(
                    item.get("evidence_doc_name")
                    or item.get("doc_name")
                    or row["doc_name"]
                ),
                text=item.get("evidence_text") or item.get("text"),
                page_number=FinanceBenchEndpoint._page_number(
                    item.get("evidence_page_num", item.get("page_number"))
                ),
            )
            for item in evidence_rows
        )
        primary_document = str(row["doc_name"])
        document_ids = tuple(
            dict.fromkeys(
                (primary_document, *(item.document_id for item in evidence))
            )
        )
        answer = str(row.get("answer") or "")
        return EvaluationExample(
            example_id=str(
                row.get("financebench_id")
                or row.get("question_id")
                or row["question"]
            ),
            question=str(row["question"]),
            answers=(answer,) if answer else (),
            evidence=evidence,
            answerable=bool(answer),
            answer_type="numeric" if _NUMBER_PATTERN.search(answer) else "text",
            document_ids=document_ids,
            attributes={
                key: value
                for key in (
                    "company",
                    "doc_period",
                    "question_type",
                    "dataset_subset",
                )
                if isinstance((value := row.get(key)), (str, int, float, bool))
            },
        )

    @staticmethod
    def _page_number(value: Any) -> int | None:
        if value is None:
            return None
        return int(value) + 1

    @staticmethod
    def _read_rows(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8") as handle:
            if path.suffix.casefold() == ".jsonl":
                return [json.loads(line) for line in handle if line.strip()]
            data = json.load(handle)
        if isinstance(data, dict):
            for key in ("data", "questions", "examples"):
                if isinstance(data.get(key), list):
                    return data[key]
        if not isinstance(data, list):
            raise ValueError("FinanceBench questions must be a JSON array or JSONL")
        return data
