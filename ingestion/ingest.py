"""Prepare and persist files for retrieval."""

import logging
from pathlib import Path
from typing import Any

from contracts import (
    AttachmentFailure,
    ChunkMetadata,
    IngestionResult,
    IngestionStatus,
    PreparedIngestion,
)
from exceptions import ConfigurationError, IngestionLimitError
from ingestion.builders.base import BuilderContext
from ingestion.builders.pdf_visual import pdf_visual_documents
from ingestion.builders.registry import get_builder
from ingestion.builders.text import enforce_max_characters
from ingestion.builders.vision import visual_description_document
from ingestion.chunking import chunks_to_documents, create_chunks
from ingestion.identity import document_key_for_identity
from ingestion.partition import detect_mime_type, partition_document
from ingestion.storage.artifacts import source_artifact_reference
from ingestion.storage.raw import extract_archive, store_source
from ingestion.storage.vectors import delete_stale_versions, store_documents
from ingestion.types import (
    ARCHIVES,
    IMAGE_EXTENSIONS,
    PDF_EXTENSIONS,
    VIDEO_EXTENSIONS,
)
from models.embeddings import get_embedding_model
from models.runtime import get_runtime_profile
from settings import IngestionSettings

logger = logging.getLogger(__name__)

_MIME_EXPECTATIONS = {
    **{extension: "application/pdf" for extension in PDF_EXTENSIONS},
    **{extension: "image/" for extension in IMAGE_EXTENSIONS},
    **{extension: "video/" for extension in VIDEO_EXTENSIONS - {".webm"}},
    ".zip": "application/zip",
    ".tar": "application/x-tar",
    ".tgz": "application/gzip",
}


def _warn_if_mime_mismatch(extension: str, mime_type: str) -> None:
    expected = _MIME_EXPECTATIONS.get(extension)
    if expected and not mime_type.startswith(expected):
        logger.warning("Extension %s does not match MIME type %s", extension, mime_type)


def _enforce_builder_limits(documents, settings):
    limited = []
    for document in documents:
        parts = enforce_max_characters(document.page_content, settings=settings)
        for part_index, content in enumerate(parts):
            metadata = {
                **document.metadata,
                "chunk_max_characters": settings.chunk_max_characters,
                "chunk_overlap_chars": settings.chunk_overlap_chars,
                "chunking_strategy": settings.chunking_strategy,
            }
            if len(parts) > 1:
                metadata["structure_part"] = part_index + 1
                metadata["structure_part_count"] = len(parts)
            limited.append(
                document.model_copy(
                    update={
                        "page_content": content,
                        "metadata": metadata,
                    }
                )
            )
    return limited


def prepare_file(
    file_path: str | Path,
    *,
    parent_source_id: str | None = None,
    document_id: str | None = None,
    embedding_model: Any = None,
    tenant_id: str | None = None,
    settings: IngestionSettings | None = None,
) -> PreparedIngestion:
    """Parse one file without writing vectors."""
    settings = settings or IngestionSettings.from_env()
    identity = document_id or str(Path(file_path).expanduser().resolve())
    document_key = document_key_for_identity(identity)
    source_id, stored_path = store_source(file_path, settings=settings)
    extension = stored_path.suffix.lower()
    mime_type = detect_mime_type(stored_path)
    _warn_if_mime_mismatch(extension, mime_type)

    metadata: ChunkMetadata = {
        "document_id": identity,
        "source_id": source_id,
        "parent_source_id": parent_source_id,
        "document_key": document_key,
        "source": str(stored_path),
        "source_name": stored_path.name,
        "source_extension": extension,
        "mime_type": mime_type,
    }
    if tenant_id is not None:
        if not tenant_id.strip():
            raise ValueError("tenant_id cannot be blank")
        metadata["tenant_id"] = tenant_id
    attachments: list[Path] = []
    attachment_root: Path | None = None

    if extension in ARCHIVES:
        documents = []
        attachment_root = (stored_path.parent / "extracted").resolve()
        attachments = extract_archive(
            stored_path,
            attachment_root,
            settings=settings,
        )
    elif builder := get_builder(extension):
        result = builder(
            stored_path,
            dict(metadata),
            BuilderContext(
                settings=settings,
                attachment_directory=stored_path.parent / "attachments",
                embedding_model=embedding_model,
            ),
        )
        documents = _enforce_builder_limits(list(result.documents), settings)
        attachments = list(result.attachments)
    else:
        chunks = create_chunks(
            partition_document(stored_path),
            embedding_model=embedding_model,
            settings=settings,
        )
        chunk_metadata = metadata
        if extension in IMAGE_EXTENSIONS:
            chunk_metadata = {
                **metadata,
                **source_artifact_reference(stored_path, source_id, mime_type),
            }
        documents = chunks_to_documents(
            chunks,
            settings=settings,
            **chunk_metadata,
        )
        if extension == ".pdf":
            documents.extend(pdf_visual_documents(chunks, metadata))
        if extension in IMAGE_EXTENSIONS:
            visual = visual_description_document(stored_path, chunk_metadata)
            if visual:
                documents.append(visual)

    return PreparedIngestion(
        source_id=source_id,
        document_key=document_key,
        documents=tuple(documents),
        attachments=tuple(attachments),
        attachment_root=attachment_root,
    )


def persist_prepared(
    prepared: PreparedIngestion,
    *,
    collection_name: str = "rag_docs",
    profile: Any = None,
    embedding_model: Any = None,
) -> tuple[str, ...]:
    """Store prepared documents and remove superseded vectors."""
    storage_kwargs: dict[str, Any] = {}
    if profile is not None:
        runtime = get_runtime_profile(profile)
        embedding_model = embedding_model or get_embedding_model(runtime)
        storage_kwargs = {
            "embedding_model": embedding_model,
            "vector_backend": runtime.vector_backend,
            "persist_directory": runtime.chroma_persist_directory,
            "profile": runtime,
        }

    new_ids = store_documents(
        list(prepared.documents),
        collection_name=collection_name,
        **storage_kwargs,
    )
    # Store first so a failed write leaves the previous version searchable.
    delete_stale_versions(
        collection_name,
        prepared.document_key,
        keep_ids=new_ids,
        **storage_kwargs,
    )
    # Hybrid indexes are process-local snapshots and must not survive writes.
    try:
        from retrieval.hybrid import clear_bm25_cache

        clear_bm25_cache()
    except ImportError:
        pass
    return tuple(new_ids)


def ingest_file(
    file_path: str | Path,
    *,
    collection_name: str = "rag_docs",
    parent_source_id: str | None = None,
    depth: int = 0,
    document_id: str | None = None,
    profile: Any = None,
    embedding_model: Any = None,
    tenant_id: str | None = None,
    settings: IngestionSettings | None = None,
) -> IngestionResult:
    """Prepare and persist a file and its attachments."""
    # Resolve settings once at the top-level call and thread them through the
    # attachment recursion so one ingest sees one consistent configuration.
    settings = settings or IngestionSettings.from_env()
    if depth > settings.max_depth:
        raise IngestionLimitError("Maximum attachment depth exceeded")

    logger.debug("Ingesting %s into %s", file_path, collection_name)
    if settings.chunking_strategy == "semantic" and embedding_model is None:
        if profile is None:
            raise ConfigurationError(
                "Semantic chunking requires an embedding model or runtime profile"
            )
        embedding_model = get_embedding_model(get_runtime_profile(profile))
    identity = document_id or str(Path(file_path).expanduser().resolve())
    prepared = prepare_file(
        file_path,
        parent_source_id=parent_source_id,
        document_id=document_id,
        embedding_model=embedding_model,
        tenant_id=tenant_id,
        settings=settings,
    )
    stored_ids = persist_prepared(
        prepared,
        collection_name=collection_name,
        profile=profile,
        embedding_model=embedding_model,
    )

    attachment_results = []
    attachment_failures = []
    for attachment in prepared.attachments:
        try:
            relative_name = (
                attachment.relative_to(prepared.attachment_root).as_posix()
                if prepared.attachment_root
                else attachment.name
            )
            attachment_results.append(
                ingest_file(
                    attachment,
                    collection_name=collection_name,
                    parent_source_id=prepared.source_id,
                    depth=depth + 1,
                    document_id=f"{identity}::{relative_name}",
                    profile=profile,
                    embedding_model=embedding_model,
                    tenant_id=tenant_id,
                    settings=settings,
                )
            )
        except (ValueError, FileNotFoundError) as exc:
            logger.warning("Skipping attachment %s: %s", attachment.name, exc)
            attachment_failures.append(
                AttachmentFailure(
                    attachment=str(attachment),
                    exception_type=type(exc).__name__,
                    message=str(exc),
                )
            )

    partial = bool(attachment_failures) or any(
        result.status is IngestionStatus.PARTIAL for result in attachment_results
    )

    return IngestionResult(
        source_id=prepared.source_id,
        document_key=prepared.document_key,
        stored_ids=stored_ids,
        attachment_results=tuple(attachment_results),
        status=IngestionStatus.PARTIAL if partial else IngestionStatus.COMPLETE,
        attachment_failures=tuple(attachment_failures),
    )
