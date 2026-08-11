"""KILT Natural Questions adapter with explicit corpus-scope provenance."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

DEFAULT_KILT_NQ_URL = "https://dl.fbaipublicfiles.com/KILT/nq-dev-kilt.jsonl"
DEFAULT_KILT_KNOWLEDGE_URL = "https://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json"


@dataclass(frozen=True)
class KiltPreparation:
    examples: int
    documents: int
    written_documents: int
    corpus_scope: str


def _outputs(row: dict[str, Any]) -> tuple[tuple[str, ...], tuple[dict[str, Any], ...]]:
    answers = []
    provenance = []
    for output in row.get("output", ()):
        answer = output.get("answer")
        if answer is not None and str(answer) not in answers:
            answers.append(str(answer))
        provenance.extend(item for item in output.get("provenance", ()) if isinstance(item, dict))
    return tuple(answers), tuple(provenance)


class KiltNaturalQuestionsEndpoint:
    """Load KILT-NQ against the official knowledge-source record format.

    ``corpus_scope='provenance'`` is useful for fixtures and smoke tests but
    is not a valid open-domain leaderboard setting. Use ``'full'`` for a
    benchmark run; it scans and materializes the complete KILT snapshot.
    """

    def __init__(
        self,
        dataset_uri: str | Path,
        knowledge_source_uri: str | Path,
        document_directory: str | Path,
        *,
        split: str = "dev",
        corpus_scope: str = "full",
        limit: int | None = None,
        seed: int = 42,
    ) -> None:
        if corpus_scope not in {"full", "provenance"}:
            raise ValueError("KILT corpus_scope must be 'full' or 'provenance'")
        self.dataset_path = Path(dataset_uri).expanduser().resolve()
        self.knowledge_source_path = Path(knowledge_source_uri).expanduser().resolve()
        self.document_directory = Path(document_directory).expanduser().resolve()
        self.split = split
        self.corpus_scope = corpus_scope
        self.limit = limit
        self.seed = seed
        self._manifest: DatasetManifest | None = None
        self._pages: dict[str, tuple[str, str]] | None = None

    def _selected_rows(self) -> list[dict[str, Any]]:
        rows = sorted(
            json_lines(self.dataset_path),
            key=lambda row: hashlib.sha256(f"{self.seed}:{row['id']}".encode()).hexdigest(),
        )
        return rows if self.limit is None else rows[: self.limit]

    def _load_pages(self, rows: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
        if self._pages is not None:
            return self._pages
        required = {
            str(item["wikipedia_id"])
            for row in rows
            for item in _outputs(row)[1]
            if item.get("wikipedia_id") is not None
        }
        pages = {}
        for page in json_lines(self.knowledge_source_path):
            wikipedia_id = str(page["wikipedia_id"])
            if self.corpus_scope == "provenance" and wikipedia_id not in required:
                continue
            title = str(page.get("wikipedia_title") or wikipedia_id)
            paragraphs = page.get("text") or ()
            body = "\n\n".join(str(paragraph) for paragraph in paragraphs)
            pages[wikipedia_id] = (title, document_text(title, body))
        missing = required - pages.keys()
        if missing:
            raise ValueError(
                "KILT knowledge source is missing referenced pages: "
                + ", ".join(sorted(missing)[:10])
            )
        self._pages = pages
        return pages

    def load_manifest(self) -> DatasetManifest:
        if self._manifest is not None:
            return self._manifest
        rows = self._selected_rows()
        pages = self._load_pages(rows)
        documents = tuple(
            SourceDocument(
                document_id=wikipedia_id,
                uri=str(self.document_directory / document_filename(wikipedia_id)),
                display_name=title,
                media_type="text/plain",
                checksum=hashlib.sha256(content.encode()).hexdigest(),
                attributes={
                    "benchmark": "kilt-nq",
                    "corpus_scope": self.corpus_scope,
                },
            )
            for wikipedia_id, (title, content) in sorted(pages.items())
        )
        examples = []
        for row in rows:
            answers, provenance = _outputs(row)
            evidence = tuple(
                EvidenceReference(
                    document_id=str(item["wikipedia_id"]),
                    section=str(item.get("section")) if item.get("section") else None,
                    paragraph_id=(
                        int(item["start_paragraph_id"])
                        if item.get("start_paragraph_id") is not None
                        else None
                    ),
                    start_offset=(
                        int(item["start_character"])
                        if item.get("start_character") is not None
                        else None
                    ),
                    end_offset=(
                        int(item["end_character"])
                        if item.get("end_character") is not None
                        else None
                    ),
                )
                for item in provenance
            )
            document_ids = tuple(dict.fromkeys(item.document_id for item in evidence))
            examples.append(
                EvaluationExample(
                    example_id=str(row["id"]),
                    question=str(row["input"]),
                    answers=answers,
                    evidence=evidence,
                    answerable=bool(answers),
                    answer_type="short_text",
                    document_ids=document_ids,
                    attributes={
                        "split": self.split,
                        "corpus_scope": self.corpus_scope,
                    },
                )
            )
        self._manifest = DatasetManifest(
            dataset_id="kilt-nq",
            version=(
                f"{self.split}-{self.corpus_scope}-seed-{self.seed}-limit-{self.limit or 'all'}"
            ),
            documents=documents,
            examples=tuple(examples),
        )
        return self._manifest

    def materialize(self) -> KiltPreparation:
        rows = self._selected_rows()
        pages = self._load_pages(rows)
        written = sum(
            write_document(self.document_directory, wikipedia_id, content)
            for wikipedia_id, (_, content) in pages.items()
        )
        return KiltPreparation(
            examples=len(rows),
            documents=len(pages),
            written_documents=written,
            corpus_scope=self.corpus_scope,
        )

    def validate_files(self) -> tuple[str, ...]:
        return tuple(
            document.document_id
            for document in self.load_manifest().documents
            if not Path(document.uri).is_file()
        )


def download_kilt_nq(
    dataset_path: str | Path,
    *,
    url: str = DEFAULT_KILT_NQ_URL,
    force: bool = False,
    expected_sha256: str | None = None,
) -> Path:
    dataset_path = Path(dataset_path).expanduser().resolve()
    if force or not dataset_path.is_file():
        download_file(url, dataset_path, expected_sha256=expected_sha256)
    return dataset_path


def download_kilt_knowledge_source(
    knowledge_source_path: str | Path,
    *,
    url: str = DEFAULT_KILT_KNOWLEDGE_URL,
    force: bool = False,
    expected_sha256: str | None = None,
) -> Path:
    knowledge_source_path = Path(knowledge_source_path).expanduser().resolve()
    if force or not knowledge_source_path.is_file():
        download_file(url, knowledge_source_path, expected_sha256=expected_sha256)
    return knowledge_source_path
