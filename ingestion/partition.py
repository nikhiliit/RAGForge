"""Partition supported local files into Unstructured elements."""

import logging
import multiprocessing
from pathlib import Path

import filetype

from ingestion.types import (
    IMAGE_EXTENSIONS,
    PDF_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    supported_extensions,
)
from settings import IngestionSettings

logger = logging.getLogger(__name__)


def detect_mime_type(file_path):
    """Inspect binary signatures where possible; do not trust extensions alone."""
    kind = filetype.guess(str(file_path))
    return kind.mime if kind else "text/plain"


def _partition_document_impl(file_path):
    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Document file not found: {path}")

    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(supported_extensions())
        raise ValueError(f"Unsupported file type '{extension or '[none]'}'. Supported: {supported}")

    if extension in PDF_EXTENSIONS:
        from unstructured.partition.pdf import partition_pdf

        elements = partition_pdf(
            filename=str(path),
            strategy="hi_res",
            infer_table_structure=True,
            extract_image_block_types=["Image"],
            extract_image_block_to_payload=True,
        )
    elif extension in IMAGE_EXTENSIONS:
        from unstructured.partition.image import partition_image

        elements = partition_image(filename=str(path), strategy="ocr_only")
    else:
        from unstructured.partition.auto import partition

        elements = partition(filename=str(path))

    logger.debug("Partitioned %s into %d elements", path.name, len(elements))
    return elements


def _partition_worker(connection, file_path, memory_mb):
    try:
        try:
            import resource

            memory_bytes = memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except (ImportError, OSError, ValueError):
            pass
        connection.send(("ok", _partition_document_impl(file_path)))
    except Exception as exc:
        connection.send(("error", type(exc).__name__, str(exc)))
    finally:
        connection.close()


def partition_document(file_path):
    """Partition in an optional timeout/memory-constrained worker process."""
    settings = IngestionSettings.from_env()
    if not settings.parser_isolation_enabled:
        return _partition_document_impl(file_path)

    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(
        target=_partition_worker,
        args=(child, str(Path(file_path).resolve()), settings.parser_memory_mb),
    )
    process.start()
    child.close()
    if not parent.poll(settings.parser_timeout_seconds):
        process.terminate()
        process.join(timeout=5)
        raise TimeoutError(f"Document parser exceeded {settings.parser_timeout_seconds} seconds")
    payload = parent.recv()
    process.join(timeout=5)
    if payload[0] == "error":
        raise RuntimeError(f"Parser worker {payload[1]}: {payload[2]}")
    return payload[1]
