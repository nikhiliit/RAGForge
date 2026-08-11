"""2WikiMultiHopQA adapter with supporting-fact and reasoning-path metadata."""

import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_sources.benchmark_utils import (
    document_filename,
    document_text,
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

DEFAULT_TWOWIKI_URL = "https://www.dropbox.com/s/ms2m13252h6xubs/data_ids_april7.zip?dl=1"


@dataclass(frozen=True)
class TwoWikiPreparation:
    examples: int
    documents: int
    written_documents: int


class TwoWikiEndpoint:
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
            key=lambda row: hashlib.sha256(f"{self.seed}:{row['_id']}".encode()).hexdigest(),
        )
        return rows if self.limit is None else rows[: self.limit]

    @staticmethod
    def _documents(rows: list[dict[str, Any]]) -> dict[str, str]:
        documents: dict[str, str] = {}
        for row in rows:
            for title, sentences in row.get("context", ()):
                content = document_text(str(title), " ".join(str(item) for item in sentences))
                previous = documents.setdefault(str(title), content)
                if previous != content:
                    raise ValueError(f"Conflicting 2Wiki text for document {title}")
        return documents

    def load_manifest(self) -> DatasetManifest:
        if self._manifest is not None:
            return self._manifest
        rows = self._selected_rows()
        texts = self._documents(rows)
        documents = tuple(
            SourceDocument(
                document_id=title,
                uri=str(self.document_directory / document_filename(title)),
                display_name=title,
                media_type="text/plain",
                checksum=hashlib.sha256(content.encode()).hexdigest(),
                attributes={"benchmark": "2wikimultihopqa"},
            )
            for title, content in sorted(texts.items())
        )
        examples = []
        for row in rows:
            context = {
                str(title): tuple(str(sentence) for sentence in sentences)
                for title, sentences in row.get("context", ())
            }
            supporting = tuple(
                EvidenceReference(
                    document_id=str(title),
                    sentence_id=int(sentence_id),
                    text=(
                        context[str(title)][int(sentence_id)]
                        if str(title) in context and int(sentence_id) < len(context[str(title)])
                        else None
                    ),
                )
                for title, sentence_id in row.get("supporting_facts", ())
            )
            evidence_path = tuple(
                " | ".join(str(part) for part in step) if isinstance(step, list) else str(step)
                for step in row.get("evidences", ())
            )
            document_ids = tuple(dict.fromkeys(item.document_id for item in supporting))
            examples.append(
                EvaluationExample(
                    example_id=str(row["_id"]),
                    question=str(row["question"]),
                    answers=(str(row["answer"]),),
                    evidence=supporting,
                    answerable=True,
                    answer_type=str(row.get("type") or "text"),
                    document_ids=document_ids,
                    reasoning_steps=evidence_path,
                    attributes={"split": self.split},
                )
            )
        self._manifest = DatasetManifest(
            dataset_id="2wikimultihopqa",
            version=f"{self.split}-seed-{self.seed}-limit-{self.limit or 'all'}",
            documents=documents,
            examples=tuple(examples),
        )
        return self._manifest

    def materialize(self) -> TwoWikiPreparation:
        rows = self._selected_rows()
        documents = self._documents(rows)
        written = sum(
            write_document(self.document_directory, title, content)
            for title, content in documents.items()
        )
        return TwoWikiPreparation(len(rows), len(documents), written)

    def validate_files(self) -> tuple[str, ...]:
        return tuple(
            document.document_id
            for document in self.load_manifest().documents
            if not Path(document.uri).is_file()
        )


def download_twowiki(
    destination: str | Path,
    *,
    url: str = DEFAULT_TWOWIKI_URL,
    force: bool = False,
    expected_sha256: str | None = None,
) -> Path:
    destination = Path(destination).expanduser().resolve()
    if force or not destination.is_file():
        archive = destination.with_suffix(".zip")
        download_file(url, archive, expected_sha256=expected_sha256)
        with zipfile.ZipFile(archive) as handle:
            candidates = [
                member
                for member in handle.infolist()
                if not member.is_dir()
                and Path(member.filename).name.casefold() == destination.name.casefold()
            ]
            if not candidates:
                candidates = [
                    member
                    for member in handle.infolist()
                    if not member.is_dir() and Path(member.filename).name.casefold() == "dev.json"
                ]
            if len(candidates) != 1:
                raise ValueError(f"Could not identify one {destination.name} in 2Wiki archive")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with handle.open(candidates[0]) as source, destination.open("wb") as output:
                output.write(source.read())
    return destination
