"""PGVector access: connection, retriever, upsert, and version supersession."""

import json
import logging

import psycopg
from langchain_core.documents import Document
from langchain_postgres import PGVector

from exceptions import ConfigurationError, UnsupportedBackendError
from ingestion.identity import vector_id_for_document
from models.embeddings import get_embedding_model
from models.runtime import get_runtime_profile
from settings import AppSettings

logger = logging.getLogger(__name__)


def _backend(vector_backend=None, profile=None):
    return vector_backend or get_runtime_profile(profile).vector_backend


def get_connection_string():
    connection = AppSettings.from_env().database_url
    if not connection:
        raise ConfigurationError("DATABASE_URL environment variable is not set")

    # langchain-postgres uses psycopg (v3); force that dialect for a plain URL.
    if connection.startswith("postgresql://"):
        connection = connection.replace("postgresql://", "postgresql+psycopg://", 1)
    return connection


def get_vectorstore(collection_name="rag_docs", embedding_model=None, vector_backend=None,
                    persist_directory=None, profile=None):
    backend = _backend(vector_backend, profile)
    if backend == "chroma":
        from ingestion.storage.chroma_vectors import get_vectorstore as get_chroma_vectorstore
        runtime = get_runtime_profile(profile)
        return get_chroma_vectorstore(
            collection_name,
            embedding_model=embedding_model or get_embedding_model(runtime),
            persist_directory=persist_directory or runtime.chroma_persist_directory,
        )
    if backend != "pgvector":
        raise UnsupportedBackendError(f"Unsupported vector backend: {backend}")
    return PGVector(
        embeddings=embedding_model or get_embedding_model(),
        collection_name=collection_name,
        connection=get_connection_string(),
        use_jsonb=True,
    )


def get_retriever(collection_name="rag_docs", k=4, embedding_model=None, metadata_filter=None,
                  vector_backend=None, persist_directory=None, profile=None):
    """Return the standard retriever, optionally constrained by exact metadata.

    ``metadata_filter`` uses PGVector's JSONB equality filtering.  It is
    intentionally optional so existing global retrieval keeps its behavior.
    """
    backend = _backend(vector_backend, profile)
    if backend == "chroma":
        from ingestion.storage.chroma_vectors import get_retriever as get_chroma_retriever
        runtime = get_runtime_profile(profile)
        return get_chroma_retriever(
            collection_name,
            k,
            embedding_model or get_embedding_model(runtime),
            metadata_filter=metadata_filter,
            persist_directory=persist_directory or runtime.chroma_persist_directory,
        )
    vectorstore = get_vectorstore(collection_name, embedding_model=embedding_model,
                                  vector_backend=backend, profile=profile)
    search_kwargs = {"k": k}
    if metadata_filter:
        search_kwargs["filter"] = dict(metadata_filter)
    return vectorstore.as_retriever(search_kwargs=search_kwargs)


def get_all_documents(collection_name, metadata_filter=None, vector_backend=None,
                      persist_directory=None, profile=None):
    """Load every stored document in a collection as LangChain Documents.

    Retrievers like BM25 index in memory rather than querying a vector
    store, so they need the full corpus up front instead of a similarity
    search. Uses the same raw-SQL-against-langchain_pg_embedding approach as
    delete_stale_versions below, since PGVector's own API has no "fetch all"
    method -- only similarity search.
    """
    backend = _backend(vector_backend, profile)
    if backend == "chroma":
        from ingestion.storage.chroma_vectors import get_all_documents as get_all_chroma_documents
        runtime = get_runtime_profile(profile)
        return get_all_chroma_documents(
            collection_name,
            metadata_filter=metadata_filter,
            persist_directory=persist_directory or runtime.chroma_persist_directory,
        )
    if backend != "pgvector":
        raise UnsupportedBackendError(f"Unsupported vector backend: {backend}")
    dsn = get_connection_string().replace("postgresql+psycopg://", "postgresql://", 1)
    where = "WHERE c.name = %s"
    parameters = [collection_name]
    if metadata_filter:
        # JSONB containment applies the exact same metadata boundary to the
        # in-memory BM25 corpus that PGVector applies to vector search.
        where += " AND e.cmetadata @> %s::jsonb"
        parameters.append(json.dumps(dict(metadata_filter)))
    with psycopg.connect(dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT e.document, e.cmetadata
                FROM langchain_pg_embedding e
                JOIN langchain_pg_collection c ON e.collection_id = c.uuid
                {where}
                """.format(where=where),
                parameters,
            )
            rows = cursor.fetchall()
    return [Document(page_content=text, metadata=metadata or {}) for text, metadata in rows]


def _document_id(document, ordinal):
    return vector_id_for_document(document, ordinal)


def store_documents(documents, collection_name="rag_docs", embedding_model=None,
                    vector_backend=None, persist_directory=None, profile=None):
    """Embed and upsert the supplied LangChain Documents into PGVector.

    Ids are derived from (source, position-within-this-ingestion-call), so
    re-running ingestion on an unchanged file overwrites the same rows
    instead of duplicating them. This only covers same-source, same-run
    idempotency: editing the source file changes its source_id, so the
    previous version's rows aren't touched by this alone (see
    ``delete_stale_versions`` below, called from the pipeline after this
    function succeeds, so a failed store leaves the prior version intact).
    """
    if not documents:
        logger.debug("No documents to store")
        return []

    backend = _backend(vector_backend, profile)
    if backend == "chroma":
        from ingestion.storage.chroma_vectors import store_documents as store_chroma_documents
        runtime = get_runtime_profile(profile)
        return store_chroma_documents(
            documents,
            collection_name,
            embedding_model or get_embedding_model(runtime),
            persist_directory=persist_directory or runtime.chroma_persist_directory,
        )
    if backend != "pgvector":
        raise UnsupportedBackendError(f"Unsupported vector backend: {backend}")

    vectorstore = get_vectorstore(collection_name, embedding_model=embedding_model,
                                  vector_backend=backend, profile=profile)
    ids = [_document_id(document, ordinal) for ordinal, document in enumerate(documents)]
    logger.debug("Storing %d documents in %s", len(documents), collection_name)
    ids = vectorstore.add_documents(documents, ids=ids)
    logger.debug("Updated PGVector collection %s", collection_name)
    return ids


def delete_stale_versions(collection_name, document_key, keep_ids, embedding_model=None,
                          vector_backend=None, persist_directory=None, profile=None):
    """Delete vectors left behind by an earlier version of the same logical document.

    ``document_key`` is a content-independent identity (derived from the
    file's path, or an explicit --document-id) that stays stable across
    edits, so it's what superseding is keyed on. ``keep_ids`` are the ids of
    the rows that were just (re)written for the current ingestion run --
    everything else sharing this document_key is stale and gets removed.

    Keying on ids rather than source_id also catches same-byte reprocessing
    under a changed configuration (e.g. vision enrichment turned off): the
    new run produces fewer rows under the *same* source_id, and the
    now-absent trailing ones are still cleaned up since they're simply not
    in keep_ids, whereas comparing by source_id alone would have skipped
    them.

    Call this *after* the new rows are successfully stored, not before: if
    embedding or insertion fails, the previous (still valid) version must be
    left in place rather than deleted with nothing to replace it.

    Uses a direct SQL delete against langchain-postgres's own tables since
    PGVector.delete() only supports deleting by id, not by metadata filter.
    """
    if not document_key:
        return 0
    backend = _backend(vector_backend, profile)
    if backend == "chroma":
        from ingestion.storage.chroma_vectors import delete_stale_versions as delete_chroma_stale_versions
        runtime = get_runtime_profile(profile)
        return delete_chroma_stale_versions(
            collection_name,
            document_key,
            keep_ids,
            embedding_model=embedding_model,
            persist_directory=persist_directory or runtime.chroma_persist_directory,
        )
    if backend != "pgvector":
        raise UnsupportedBackendError(f"Unsupported vector backend: {backend}")
    dsn = get_connection_string().replace("postgresql+psycopg://", "postgresql://", 1)
    with psycopg.connect(dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                DELETE FROM langchain_pg_embedding e
                USING langchain_pg_collection c
                WHERE e.collection_id = c.uuid
                  AND c.name = %s
                  AND e.cmetadata ->> 'document_key' = %s
                  AND NOT (e.id = ANY(%s::text[]))
                """,
                (collection_name, document_key, list(keep_ids)),
            )
            deleted = cursor.rowcount
        connection.commit()
    return deleted
