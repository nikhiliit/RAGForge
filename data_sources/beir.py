"""BEIR-format retrieval benchmark adapter."""

import hashlib
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from data_sources.benchmark_utils import (
    document_filename,
    document_text,
    json_lines,
    write_document,
)
from data_sources.contracts import (
    DatasetManifest,
    EvaluationExample,
    EvidenceReference,
    SourceDocument,
)
from data_sources.download import download_file

DEFAULT_SCIFACT_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
)


@dataclass(frozen=True)
class BeirPreparation:
    documents: int
    examples: int
    written_documents: int


class BeirEndpoint:
    def __init__(
        self,
        dataset_directory: str | Path,
        document_directory: str | Path,
        *,
        dataset_name: str = "scifact",
        split: str = "test",
        limit: int | None = None,
        seed: int = 42,
    ) -> None:
        self.dataset_directory = Path(dataset_directory).expanduser().resolve()
        self.document_directory = Path(document_directory).expanduser().resolve()
        self.dataset_name = dataset_name
        self.split = split
        self.limit = limit
        self.seed = seed
        self._manifest: DatasetManifest | None = None

    @property
    def corpus_path(self) -> Path:
        return self.dataset_directory / "corpus.jsonl"

    @property
    def queries_path(self) -> Path:
        return self.dataset_directory / "queries.jsonl"

    @property
    def qrels_path(self) -> Path:
        return self.dataset_directory / "qrels" / f"{self.split}.tsv"

    def load_manifest(self) -> DatasetManifest:
        if self._manifest is not None:
            return self._manifest
        corpus = {str(row["_id"]): row for row in json_lines(self.corpus_path)}
        queries = {str(row["_id"]): str(row["text"]) for row in json_lines(self.queries_path)}
        qrels: dict[str, dict[str, int]] = defaultdict(dict)
        with self.qrels_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                parts = line.rstrip("\n").split("\t")
                if line_number == 1 and parts[0].casefold() in {"query-id", "query_id"}:
                    continue
                if len(parts) != 3:
                    raise ValueError(f"Invalid qrels row at {self.qrels_path}:{line_number}")
                query_id, document_id, relevance = parts
                qrels[query_id][document_id] = int(relevance)

        selected = sorted(
            qrels,
            key=lambda item: hashlib.sha256(f"{self.seed}:{item}".encode()).hexdigest(),
        )
        if self.limit is not None:
            selected = selected[: self.limit]
        documents = tuple(
            SourceDocument(
                document_id=document_id,
                uri=str(self.document_directory / document_filename(document_id)),
                display_name=str(row.get("title") or document_id),
                media_type="text/plain",
                checksum=hashlib.sha256(
                    document_text(str(row.get("title") or ""), str(row.get("text") or "")).encode()
                ).hexdigest(),
                attributes={"benchmark": f"beir-{self.dataset_name}"},
            )
            for document_id, row in sorted(corpus.items())
        )
        examples = tuple(
            EvaluationExample(
                example_id=query_id,
                question=queries[query_id],
                answers=(),
                evidence=tuple(
                    EvidenceReference(document_id=document_id, relevance=relevance)
                    for document_id, relevance in sorted(qrels[query_id].items())
                    if relevance > 0
                ),
                answerable=False,
                answer_type="retrieval",
                document_ids=tuple(
                    document_id
                    for document_id, relevance in sorted(qrels[query_id].items())
                    if relevance > 0
                ),
                attributes={"split": self.split},
            )
            for query_id in selected
        )
        self._manifest = DatasetManifest(
            dataset_id=f"beir-{self.dataset_name}",
            version=f"{self.split}-seed-{self.seed}-limit-{self.limit or 'all'}",
            documents=documents,
            examples=examples,
        )
        return self._manifest

    def materialize(self) -> BeirPreparation:
        corpus = list(json_lines(self.corpus_path))
        written = sum(
            write_document(
                self.document_directory,
                str(row["_id"]),
                document_text(str(row.get("title") or ""), str(row.get("text") or "")),
            )
            for row in corpus
        )
        return BeirPreparation(
            documents=len(corpus),
            examples=len(self.load_manifest().examples),
            written_documents=written,
        )

    def validate_files(self) -> tuple[str, ...]:
        return tuple(
            document.document_id
            for document in self.load_manifest().documents
            if not Path(document.uri).is_file()
        )


def download_beir_scifact(
    dataset_directory: str | Path,
    *,
    url: str = DEFAULT_SCIFACT_URL,
    force: bool = False,
    expected_sha256: str | None = None,
) -> Path:
    destination = Path(dataset_directory).expanduser().resolve()
    archive_path = destination.parent / "scifact.zip"
    if force or not archive_path.is_file():
        download_file(url, archive_path, expected_sha256=expected_sha256)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination.parent / member.filename).resolve()
            if not target.is_relative_to(destination.parent.resolve()):
                raise ValueError("BEIR archive contains an unsafe path")
        archive.extractall(destination.parent)
    if not destination.is_dir():
        raise ValueError(f"BEIR archive did not create {destination}")
    return destination
