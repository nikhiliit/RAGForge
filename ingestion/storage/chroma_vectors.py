"""Persistent Chroma vector-store adapter."""

import logging
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from ingestion.identity import vector_id_for_document

logger = logging.getLogger(__name__)


def _embedding_identity(embedding_model):
    if embedding_model is None:
        return None
    return str(
        getattr(embedding_model, "model_name", None)
        or getattr(embedding_model, "model", None)
        or type(embedding_model).__name__
    )


def get_vectorstore(collection_name, embedding_model=None, persist_directory="data/chroma"):
    try:
        from langchain_chroma import Chroma
    except ImportError as exc:
        raise ImportError(
            "The Chroma backend requires 'langchain-chroma'. Install project requirements."
        ) from exc

    persist_path = Path(persist_directory).expanduser().resolve()
    persist_path.mkdir(parents=True, exist_ok=True)
    embedding_identity = _embedding_identity(embedding_model)
    collection_metadata = {"hnsw:space": "cosine"}
    if embedding_identity:
        collection_metadata["embedding_model"] = embedding_identity
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=str(persist_path),
        collection_metadata=collection_metadata,
    )

    actual_identity = (vectorstore._collection.metadata or {}).get("embedding_model")
    if embedding_identity and actual_identity and actual_identity != embedding_identity:
        raise ValueError(
            f"Chroma collection '{collection_name}' was created with embedding model "
            f"'{actual_identity}', not '{embedding_identity}'. Use a separate collection."
        )
    return vectorstore


def get_retriever(
    collection_name, k, embedding_model, metadata_filter=None, persist_directory="data/chroma"
):
    vectorstore = get_vectorstore(collection_name, embedding_model, persist_directory)
    search_kwargs = {"k": k}
    if metadata_filter:
        search_kwargs["filter"] = dict(metadata_filter)
    return vectorstore.as_retriever(search_kwargs=search_kwargs)


def get_all_documents(collection_name, metadata_filter=None, persist_directory="data/chroma"):
    vectorstore = get_vectorstore(collection_name, persist_directory=persist_directory)
    get_kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
    if metadata_filter:
        get_kwargs["where"] = dict(metadata_filter)
    result = vectorstore.get(**get_kwargs)
    ids = result.get("ids") or []
    texts = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    return [
        Document(page_content=text, metadata=metadata or {}, id=document_id)
        for document_id, text, metadata in zip(ids, texts, metadatas, strict=True)
    ]


def store_documents(documents, collection_name, embedding_model, persist_directory="data/chroma"):
    if not documents:
        logger.debug("No documents to store")
        return []
    vectorstore = get_vectorstore(collection_name, embedding_model, persist_directory)
    ids = [vector_id_for_document(document, ordinal) for ordinal, document in enumerate(documents)]
    logger.debug(
        "Storing %d documents in Chroma collection %s",
        len(documents),
        collection_name,
    )
    vectorstore.add_documents(documents, ids=ids)
    logger.debug("Updated Chroma collection %s", collection_name)
    return ids


def delete_stale_versions(
    collection_name, document_key, keep_ids, embedding_model=None, persist_directory="data/chroma"
):
    if not document_key:
        return 0
    vectorstore = get_vectorstore(collection_name, embedding_model, persist_directory)
    result = vectorstore.get(where={"document_key": document_key}, include=[])
    stale_ids = [
        document_id for document_id in result.get("ids", []) if document_id not in set(keep_ids)
    ]
    if stale_ids:
        vectorstore.delete(ids=stale_ids)
    return len(stale_ids)
