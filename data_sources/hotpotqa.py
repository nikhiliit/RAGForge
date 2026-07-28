"""HotpotQA TXT corpus adapter."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_sources.contracts import (
    DatasetManifest,
    EvaluationExample,
    EvidenceReference,
    SourceDocument,
)
from data_sources.download import download_file

DEFAULT_HOTPOTQA_URL = (
    "https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/main/"
    "hotpot_dev_distractor_v1.json?download=true"
)
_NUMBER_PATTERN = re.compile(r"[-+]?\d")


@dataclass(frozen=True)
class HotpotQaPreparation:
    examples: int
    documents: int
    written_documents: int


class HotpotQaEndpoint:
    def __init__(
        self,
        dataset_uri: str | Path,
        document_directory: str | Path,
        *,
        limit: int | None = 150,
        seed: int = 42,
    ) -> None:
        self.dataset_path = Path(dataset_uri).expanduser().resolve()
        self.document_directory = Path(document_directory).expanduser().resolve()
        self.limit = limit
        self.seed = seed
        self._manifest: DatasetManifest | None = None

    def load_manifest(self) -> DatasetManifest:
        if self._manifest is not None:
            return self._manifest
        rows = self._selected_rows()
        document_texts = _document_texts(rows)
        documents = tuple(
            SourceDocument(
                document_id=title,
                uri=str(self.document_directory / _document_filename(title)),
                display_name=title,
                media_type="text/plain",
                checksum=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            )
            for title, text in sorted(document_texts.items())
        )
        examples = tuple(_example(row) for row in rows)
        self._manifest = DatasetManifest(
            dataset_id="hotpotqa",
            version=f"distractor-dev-seed-{self.seed}-limit-{self.limit or 'all'}",
            documents=documents,
            examples=examples,
        )
        return self._manifest

    def materialize(self) -> HotpotQaPreparation:
        rows = self._selected_rows()
        documents = _document_texts(rows)
        self.document_directory.mkdir(parents=True, exist_ok=True)
        written = 0
        for title, text in documents.items():
            path = self.document_directory / _document_filename(title)
            if path.is_file() and path.read_text(encoding="utf-8") == text:
                continue
            path.write_text(text, encoding="utf-8")
            written += 1
        return HotpotQaPreparation(
            examples=len(rows),
            documents=len(documents),
            written_documents=written,
        )

    def validate_files(self) -> tuple[str, ...]:
        manifest = self.load_manifest()
        return tuple(
            document.document_id
            for document in manifest.documents
            if not _matches_document(document)
        )

    def _selected_rows(self) -> list[dict[str, Any]]:
        if not self.dataset_path.is_file():
            raise FileNotFoundError(self.dataset_path)
        data = json.loads(self.dataset_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("HotpotQA dataset must be a JSON array")
        rows = sorted(
            data,
            key=lambda row: hashlib.sha256(
                f"{self.seed}:{row['_id']}".encode()
            ).hexdigest(),
        )
        return rows if self.limit is None else rows[: self.limit]


def download_hotpotqa(
    dataset_path: str | Path,
    *,
    url: str = DEFAULT_HOTPOTQA_URL,
    force: bool = False,
    expected_sha256: str | None = None,
) -> Path:
    dataset_path = Path(dataset_path).expanduser().resolve()
    if force or not dataset_path.is_file():
        download_file(url, dataset_path, expected_sha256=expected_sha256)
    try:
        payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Downloaded HotpotQA file is not valid JSON") from exc
    if not isinstance(payload, list) or not payload:
        raise ValueError("Downloaded HotpotQA dataset must be a non-empty JSON array")
    return dataset_path


def _document_filename(title: str) -> str:
    return f"{hashlib.sha256(title.encode('utf-8')).hexdigest()}.txt"


def _matches_document(document: SourceDocument) -> bool:
    path = Path(document.uri)
    if not path.is_file():
        return False
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    return checksum == document.checksum


def _document_texts(rows: list[dict[str, Any]]) -> dict[str, str]:
    sentences_by_title: dict[str, list[str]] = {}
    for row in rows:
        for title, sentences in row["context"]:
            collected = sentences_by_title.setdefault(str(title), [])
            for sentence in sentences:
                value = str(sentence).strip()
                if value and value not in collected:
                    collected.append(value)
    return {
        title: f"{title}\n\n{' '.join(sentences)}\n"
        for title, sentences in sentences_by_title.items()
    }


def _example(row: dict[str, Any]) -> EvaluationExample:
    context = {
        str(title): tuple(str(sentence).strip() for sentence in sentences)
        for title, sentences in row["context"]
    }
    evidence = []
    for title, sentence_index in row["supporting_facts"]:
        title = str(title)
        sentences = context.get(title)
        if sentences is None or not 0 <= int(sentence_index) < len(sentences):
            raise ValueError(
                f"Invalid supporting fact for {row['_id']}: {title}/{sentence_index}"
            )
        evidence.append(
            EvidenceReference(
                document_id=title,
                text=sentences[int(sentence_index)],
            )
        )
    answer = str(row["answer"])
    normalized_answer = answer.casefold().strip()
    if normalized_answer in {"yes", "no"}:
        answer_type = "yes_no"
    elif _NUMBER_PATTERN.search(answer):
        answer_type = "numeric"
    else:
        answer_type = "text"
    return EvaluationExample(
        example_id=str(row["_id"]),
        question=str(row["question"]),
        answers=(answer,),
        evidence=tuple(evidence),
        answerable=True,
        answer_type=answer_type,
        document_ids=tuple(dict.fromkeys(item.document_id for item in evidence)),
        attributes={
            key: value
            for key in ("type", "level")
            if isinstance((value := row.get(key)), (str, int, float, bool))
        },
    )
