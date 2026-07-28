"""Resumable dataset ingestion."""

import json
import logging
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from contracts import IngestionResult, IngestionStatus
from data_sources.contracts import DatasetEndpoint, SourceDocument
from exceptions import ConfigurationError
from fingerprints import configuration_fingerprint
from ingestion.storage.raw import sha256_file
from settings import IngestionSettings

logger = logging.getLogger(__name__)
IngestCallable = Callable[..., IngestionResult]


@dataclass(frozen=True)
class DatasetIngestionResult:
    dataset_id: str
    collection_name: str
    documents: tuple[IngestionResult, ...]


@dataclass(frozen=True)
class DocumentIngestionRecord:
    dataset_id: str
    dataset_version: str
    collection_name: str
    profile: str
    document_id: str
    checksum: str
    status: str
    vector_count: int = 0
    error: str | None = None


@dataclass(frozen=True)
class ResumableIngestionSummary:
    dataset_id: str
    scheduled_documents: int
    completed_documents: int
    skipped_documents: int
    failed_documents: tuple[str, ...]
    stored_vectors: int
    partial_documents: tuple[str, ...] = ()


class IngestionCheckpointStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()

    def successful_checksums(self) -> dict[tuple[str, str, str, str, str], str]:
        if not self.path.is_file():
            return {}
        records: dict[tuple[str, str, str, str, str], str] = {}
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (
                    str(row["dataset_id"]),
                    str(row.get("dataset_version", "")),
                    str(row["collection_name"]),
                    str(row["profile"]),
                    str(row["document_id"]),
                )
                if row["status"] == "success":
                    records[key] = str(row["checksum"])
                else:
                    records.pop(key, None)
        return records

    def append(self, record: DocumentIngestionRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def ingest_dataset(
    endpoint: DatasetEndpoint,
    *,
    collection_name: str,
    profile: Any = None,
    embedding_model: Any = None,
) -> DatasetIngestionResult:
    from ingestion.ingest import ingest_file

    manifest = endpoint.load_manifest()
    results = tuple(
        ingest_file(
            document.uri,
            document_id=document.document_id,
            collection_name=collection_name,
            profile=profile,
            embedding_model=embedding_model,
        )
        for document in manifest.documents
    )
    return DatasetIngestionResult(
        dataset_id=manifest.dataset_id,
        collection_name=collection_name,
        documents=results,
    )


def ingest_dataset_resumable(
    endpoint: DatasetEndpoint,
    *,
    collection_name: str,
    profile: Any,
    checkpoint_path: str | Path,
    document_ids: Iterable[str] | None = None,
    limit: int | None = None,
    embedding_model: Any = None,
    ingest: IngestCallable | None = None,
) -> ResumableIngestionSummary:
    manifest = endpoint.load_manifest()
    selected_ids = frozenset(document_ids) if document_ids is not None else None
    documents = [
        document
        for document in manifest.documents
        if selected_ids is None or document.document_id in selected_ids
    ]
    if limit is not None:
        documents = documents[:limit]

    profile_name = _runtime_identity(profile, embedding_model)
    checkpoint = IngestionCheckpointStore(checkpoint_path)
    completed = checkpoint.successful_checksums()
    ingest_document = ingest
    if ingest_document is None:
        from ingestion.ingest import ingest_file

        ingest_document = ingest_file

    completed_documents = 0
    skipped_documents = 0
    stored_vectors = 0
    failed_documents = []
    partial_documents = []
    total_documents = len(documents)
    started_at = time.monotonic()

    logger.info(
        "Starting ingestion: dataset=%s documents=%d collection=%s",
        manifest.dataset_id,
        total_documents,
        collection_name,
    )

    def process(document):
        key = (
            manifest.dataset_id,
            manifest.version,
            collection_name,
            profile_name,
            document.document_id,
        )
        checksum = ""
        try:
            checksum = _document_checksum(document)
            if completed.get(key) == checksum:
                return "skipped", document, checksum, None, 0
            result = ingest_document(
                document.uri,
                document_id=document.document_id,
                collection_name=collection_name,
                profile=profile,
                embedding_model=embedding_model,
            )
            vector_count = len(result.all_stored_ids)
            status = "partial" if result.status is IngestionStatus.PARTIAL else "success"
            return status, document, checksum, None, vector_count
        except Exception as exc:
            return "failed", document, checksum, exc, 0

    workers = IngestionSettings.from_env().ingestion_workers
    if workers > 1 and embedding_model is None:
        logger.warning(
            "Concurrent ingestion is safest with an injected thread-safe embedding "
            "client; creating provider clients per document"
        )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        outcomes = executor.map(process, documents)
        for index, (status, document, checksum, error, vector_count) in enumerate(
            outcomes, start=1
        ):
            if status == "skipped":
                skipped_documents += 1
            elif status == "success":
                checkpoint.append(
                    DocumentIngestionRecord(
                        dataset_id=manifest.dataset_id,
                        dataset_version=manifest.version,
                        collection_name=collection_name,
                        profile=profile_name,
                        document_id=document.document_id,
                        checksum=checksum,
                        status="success",
                        vector_count=vector_count,
                    )
                )
                completed_documents += 1
                stored_vectors += vector_count
            elif status == "partial":
                partial_documents.append(document.document_id)
                stored_vectors += vector_count
                checkpoint.append(
                    DocumentIngestionRecord(
                        dataset_id=manifest.dataset_id,
                        dataset_version=manifest.version,
                        collection_name=collection_name,
                        profile=profile_name,
                        document_id=document.document_id,
                        checksum=checksum,
                        status="partial",
                        vector_count=vector_count,
                        error="One or more attachments were not ingested",
                    )
                )
            else:
                assert error is not None
                failed_documents.append(document.document_id)
                from reliability import classify_failure

                failure = classify_failure(error, stage="ingestion")
                error_payload = json.dumps(asdict(failure), default=str)
                checkpoint.append(
                    DocumentIngestionRecord(
                        dataset_id=manifest.dataset_id,
                        dataset_version=manifest.version,
                        collection_name=collection_name,
                        profile=profile_name,
                        document_id=document.document_id,
                        checksum=checksum,
                        status="failed",
                        error=error_payload,
                    )
                )
                logger.error(
                    "Failed to ingest %s [%s]: %s",
                    document.document_id,
                    failure.category,
                    failure.message,
                )
            _log_progress(
                index=index,
                total=total_documents,
                started_at=started_at,
                completed=completed_documents,
                skipped=skipped_documents,
                failed=len(failed_documents),
                vectors=stored_vectors,
                document_id=document.document_id,
            )

    elapsed = time.monotonic() - started_at
    logger.info(
        "Ingestion finished: completed=%d skipped=%d failed=%d vectors=%d elapsed=%s",
        completed_documents,
        skipped_documents,
        len(failed_documents),
        stored_vectors,
        _format_duration(elapsed),
    )
    return ResumableIngestionSummary(
        dataset_id=manifest.dataset_id,
        scheduled_documents=len(documents),
        completed_documents=completed_documents,
        skipped_documents=skipped_documents,
        failed_documents=tuple(failed_documents),
        stored_vectors=stored_vectors,
        partial_documents=tuple(partial_documents),
    )


def _log_progress(
    *,
    index: int,
    total: int,
    started_at: float,
    completed: int,
    skipped: int,
    failed: int,
    vectors: int,
    document_id: str,
) -> None:
    elapsed = time.monotonic() - started_at
    remaining = total - index
    eta = elapsed / index * remaining if index else 0.0
    percent = index / total * 100 if total else 100.0
    logger.info(
        "Progress %d/%d (%.1f%%): completed=%d skipped=%d failed=%d "
        "vectors=%d elapsed=%s eta=%s current=%s",
        index,
        total,
        percent,
        completed,
        skipped,
        failed,
        vectors,
        _format_duration(elapsed),
        _format_duration(eta),
        document_id,
    )


def _format_duration(seconds: float) -> str:
    total_seconds = max(0, round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def _document_checksum(document: SourceDocument) -> str:
    path = Path(document.uri)
    if path.is_file():
        checksum = sha256_file(path)
        if document.checksum and checksum != document.checksum:
            raise ValueError(f"Checksum mismatch for {document.document_id}")
        return checksum
    raise FileNotFoundError(path)


def _runtime_identity(profile: Any, embedding_model: Any) -> str:
    settings = IngestionSettings.from_env()
    profile_name = str(getattr(profile, "name", profile))
    backend = getattr(profile, "embedding_backend", None)
    base_url = getattr(profile, "embedding_base_url", None)
    model_name = getattr(embedding_model, "model_name", None) or getattr(
        embedding_model, "model", None
    )
    if model_name is None or backend is None:
        try:
            from models.runtime import get_runtime_profile

            runtime = get_runtime_profile(profile)
            model_name = model_name or runtime.embedding_model
            backend = backend or runtime.embedding_backend
            base_url = base_url or runtime.embedding_base_url
        except (ConfigurationError, ImportError):
            pass
    fingerprint = configuration_fingerprint(
        {
            "profile": profile_name,
            "embedding_backend": backend,
            "embedding_model": model_name,
            "embedding_endpoint": base_url,
            "ingestion": asdict(settings),
        }
    )
    return f"{profile_name}|configuration={fingerprint}"
