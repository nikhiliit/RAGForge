"""FinQA text/table adapter with deterministic program metadata."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_sources.benchmark_utils import (
    document_filename,
    json_array,
    write_document,
)
from data_sources.contracts import (
    DatasetManifest,
    EvaluationExample,
    EvidenceReference,
    SourceDocument,
)
from data_sources.download import download_file

DEFAULT_FINQA_URL = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/dev.json"
_PROGRAM_STEP = re.compile(r"[A-Za-z_]+\([^)]*\)")


@dataclass(frozen=True)
class FinQaPreparation:
    examples: int
    documents: int
    written_documents: int


def _report_text(row: dict[str, Any]) -> tuple[str, dict[str, str]]:
    evidence: dict[str, str] = {}
    blocks = []
    for index, text in enumerate(row.get("pre_text", ())):
        key = f"pre_text_{index}"
        evidence[key] = str(text)
        blocks.append(f"[{key}] {text}")
    table = row.get("table", ())
    if table:
        blocks.append("[table]")
        for index, cells in enumerate(table):
            key = f"table_{index}"
            rendered = " | ".join(str(cell) for cell in cells)
            evidence[key] = rendered
            blocks.append(f"[{key}] {rendered}")
    for index, text in enumerate(row.get("post_text", ())):
        key = f"post_text_{index}"
        evidence[key] = str(text)
        blocks.append(f"[{key}] {text}")
    return "\n".join(blocks).strip() + "\n", evidence


def _program(program: Any) -> tuple[str, ...]:
    if not program:
        return ()
    return tuple(match.group(0) for match in _PROGRAM_STEP.finditer(str(program)))


class FinQaEndpoint:
    def __init__(
        self,
        dataset_uri: str | Path,
        document_directory: str | Path,
        *,
        split: str = "dev",
        limit: int | None = None,
        seed: int = 42,
    ) -> None:
        self.dataset_path = Path(dataset_uri).expanduser().resolve()
        self.document_directory = Path(document_directory).expanduser().resolve()
        self.split = split
        self.limit = limit
        self.seed = seed
        self._manifest: DatasetManifest | None = None

    def _selected_rows(self) -> list[dict[str, Any]]:
        rows = sorted(
            json_array(self.dataset_path),
            key=lambda row: hashlib.sha256(f"{self.seed}:{row['id']}".encode()).hexdigest(),
        )
        return rows if self.limit is None else rows[: self.limit]

    def load_manifest(self) -> DatasetManifest:
        if self._manifest is not None:
            return self._manifest
        documents = []
        examples = []
        for row in self._selected_rows():
            document_id = str(row["id"])
            content, evidence_by_key = _report_text(row)
            qa = row["qa"]
            documents.append(
                SourceDocument(
                    document_id=document_id,
                    uri=str(self.document_directory / document_filename(document_id)),
                    display_name=document_id,
                    media_type="text/plain",
                    checksum=hashlib.sha256(content.encode()).hexdigest(),
                    attributes={"benchmark": "finqa"},
                )
            )
            gold_indices = qa.get("gold_inds") or {}
            evidence = tuple(
                EvidenceReference(
                    document_id=document_id,
                    section=str(key),
                    text=str(value or evidence_by_key.get(str(key), "")),
                )
                for key, value in gold_indices.items()
            )
            raw_answer = qa.get("answer", qa.get("exe_ans"))
            if raw_answer is None:
                raise ValueError(f"FinQA example {document_id} has no answer")
            answer = str(raw_answer)
            expected_unit = "percent" if "%" in answer else None
            examples.append(
                EvaluationExample(
                    example_id=document_id,
                    question=str(qa["question"]),
                    answers=(answer,),
                    evidence=evidence,
                    answerable=True,
                    answer_type="numeric",
                    document_ids=(document_id,),
                    program=_program(qa.get("program")),
                    expected_unit=expected_unit,
                    attributes={
                        "split": self.split,
                        "execution_answer": str(qa.get("exe_ans", raw_answer)),
                    },
                )
            )
        self._manifest = DatasetManifest(
            dataset_id="finqa",
            version=f"{self.split}-seed-{self.seed}-limit-{self.limit or 'all'}",
            documents=tuple(documents),
            examples=tuple(examples),
        )
        return self._manifest

    def materialize(self) -> FinQaPreparation:
        rows = self._selected_rows()
        written = sum(
            write_document(
                self.document_directory,
                str(row["id"]),
                _report_text(row)[0],
            )
            for row in rows
        )
        return FinQaPreparation(len(rows), len(rows), written)

    def validate_files(self) -> tuple[str, ...]:
        return tuple(
            document.document_id
            for document in self.load_manifest().documents
            if not Path(document.uri).is_file()
        )


def download_finqa(
    destination: str | Path,
    *,
    url: str = DEFAULT_FINQA_URL,
    force: bool = False,
    expected_sha256: str | None = None,
) -> Path:
    destination = Path(destination).expanduser().resolve()
    if force or not destination.is_file():
        download_file(url, destination, expected_sha256=expected_sha256)
    return destination
