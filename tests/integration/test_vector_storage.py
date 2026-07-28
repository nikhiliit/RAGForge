"""PGVector integration tests."""

import os

import pytest
from langchain_core.documents import Document

from ingestion.storage.vectors import delete_stale_versions, get_vectorstore

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RAG_RUN_DB_INTEGRATION_TESTS") != "1" or not os.getenv("DATABASE_URL"),
        reason="requires an explicitly enabled disposable database",
    ),
]


def test_delete_stale_versions_keeps_current_ids():
    collection = "rag_ingestion_delete_stale_versions_test"
    vectorstore = get_vectorstore(collection)
    try:
        documents = [
            Document(page_content="old", metadata={"document_key": "doc-1"}),
            Document(page_content="new", metadata={"document_key": "doc-1"}),
            Document(page_content="other", metadata={"document_key": "doc-2"}),
        ]
        vectorstore.add_documents(documents, ids=["old-id", "new-id", "other-id"])

        deleted = delete_stale_versions(collection, "doc-1", keep_ids=["new-id"])

        assert deleted == 1
        remaining = vectorstore.get_by_ids(["old-id", "new-id", "other-id"])
        assert {document.id for document in remaining} == {"new-id", "other-id"}
    finally:
        vectorstore.delete_collection()
