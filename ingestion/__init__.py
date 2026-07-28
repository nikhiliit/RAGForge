"""Document ingestion primitives and storage adapters."""

from importlib import import_module

__all__ = [
    "chunks_to_documents",
    "create_chunks",
    "partition_document",
    "ingest_file",
    "persist_prepared",
    "prepare_file",
    "supported_extensions",
]

_EXPORTS = {
    "chunks_to_documents": ("ingestion.chunking", "chunks_to_documents"),
    "create_chunks": ("ingestion.chunking", "create_chunks"),
    "partition_document": ("ingestion.partition", "partition_document"),
    "ingest_file": ("ingestion.ingest", "ingest_file"),
    "persist_prepared": ("ingestion.ingest", "persist_prepared"),
    "prepare_file": ("ingestion.ingest", "prepare_file"),
    "supported_extensions": ("ingestion.partition", "supported_extensions"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module_name, attribute = _EXPORTS[name]
    return getattr(import_module(module_name), attribute)
