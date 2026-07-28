"""FinanceBench source acquisition."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from data_sources.download import download_file, has_file_signature

logger = logging.getLogger(__name__)

DEFAULT_QUESTIONS_URL = (
    "https://huggingface.co/datasets/PatronusAI/financebench/"
    "resolve/main/financebench_merged.jsonl"
)


@dataclass(frozen=True)
class FinanceBenchDownload:
    examples: int
    documents: int
    downloaded: int
    existing: int
    failed: tuple[str, ...]


def _is_pdf(path: Path) -> bool:
    return has_file_signature(path, b"%PDF-")


def _read_questions(path: Path) -> list[dict]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("FinanceBench questions file is empty")
    return rows


def download_financebench(
    questions_path: str | Path,
    pdf_directory: str | Path,
    *,
    questions_url: str = DEFAULT_QUESTIONS_URL,
    workers: int = 4,
    force_questions: bool = False,
    questions_sha256: str | None = None,
) -> FinanceBenchDownload:
    questions_path = Path(questions_path).expanduser().resolve()
    pdf_directory = Path(pdf_directory).expanduser().resolve()
    questions_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_directory.mkdir(parents=True, exist_ok=True)

    if force_questions or not questions_path.is_file():
        logger.info("Downloading FinanceBench questions")
        download_file(
            questions_url,
            questions_path,
            expected_sha256=questions_sha256,
        )

    rows = _read_questions(questions_path)
    documents = {
        str(row["doc_name"]): str(row["doc_link"])
        for row in rows
        if row.get("doc_name") and row.get("doc_link")
    }
    if not documents:
        raise ValueError("FinanceBench rows do not contain document download links")

    downloaded = 0
    existing = 0
    failed = []

    def acquire(item: tuple[str, str]) -> tuple[str, str]:
        document_id, url = item
        destination = pdf_directory / f"{document_id}.pdf"
        if _is_pdf(destination):
            return document_id, "existing"
        download_file(url, destination)
        if not _is_pdf(destination):
            destination.unlink(missing_ok=True)
            raise ValueError(f"Downloaded file is not a PDF: {document_id}")
        return document_id, "downloaded"

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(acquire, item): item[0]
            for item in documents.items()
        }
        for index, future in enumerate(as_completed(futures), start=1):
            document_id = futures[future]
            try:
                _, status = future.result()
                if status == "downloaded":
                    downloaded += 1
                else:
                    existing += 1
                logger.info(
                    "FinanceBench PDF %d/%d: %s",
                    index,
                    len(documents),
                    document_id,
                )
            except Exception as exc:
                failed.append(document_id)
                logger.error("Failed to download %s: %s", document_id, exc)

    return FinanceBenchDownload(
        examples=len(rows),
        documents=len(documents),
        downloaded=downloaded,
        existing=existing,
        failed=tuple(sorted(failed)),
    )


def validate_financebench_files(
    questions_path: str | Path,
    pdf_directory: str | Path,
) -> tuple[int, int, tuple[str, ...]]:
    questions_path = Path(questions_path).expanduser().resolve()
    pdf_directory = Path(pdf_directory).expanduser().resolve()
    rows = _read_questions(questions_path)
    document_ids = sorted({str(row["doc_name"]) for row in rows})
    invalid = tuple(
        document_id
        for document_id in document_ids
        if not _is_pdf(pdf_directory / f"{document_id}.pdf")
    )
    return len(rows), len(document_ids), invalid
