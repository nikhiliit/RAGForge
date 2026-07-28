"""Regression tests for identity, resumability, sanitization, and accounting."""

from dataclasses import asdict

import pytest
from langchain_core.documents import Document

from contracts import (
    AttachmentFailure,
    GenerationResult,
    IngestionResult,
    IngestionStatus,
    QueryResult,
)
from data_sources.contracts import DatasetManifest, SourceDocument
from data_sources.ingestion import ingest_dataset_resumable
from fingerprints import configuration_fingerprint
from generation.prompts import format_documents
from ingestion.identity import vector_id_for_document
from usage import UsageCounter, UsageTrackingEmbeddings, track_usage


def test_vector_ids_distinguish_logical_documents_with_identical_bytes():
    first = Document(
        page_content="same",
        metadata={"document_key": "first", "source_id": "same-bytes"},
    )
    second = Document(
        page_content="same",
        metadata={"document_key": "second", "source_id": "same-bytes"},
    )

    assert vector_id_for_document(first, 0) != vector_id_for_document(second, 0)
    assert vector_id_for_document(first, 0) == vector_id_for_document(first, 0)


def test_configuration_fingerprint_is_order_independent_and_sensitive():
    first = configuration_fingerprint({"model": "a", "options": {"k": 4}})
    reordered = configuration_fingerprint({"options": {"k": 4}, "model": "a"})
    changed = configuration_fingerprint({"model": "a", "options": {"k": 5}})

    assert first == reordered
    assert first != changed


def test_partial_ingestion_is_explicit_and_retried(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("content", encoding="utf-8")

    class Endpoint:
        def load_manifest(self):
            return DatasetManifest(
                dataset_id="sample",
                version="1",
                documents=(
                    SourceDocument(
                        document_id="source",
                        uri=str(source),
                        display_name="Source",
                        media_type="text/plain",
                    ),
                ),
                examples=(),
            )

    calls = 0

    def ingest(path, **kwargs):
        nonlocal calls
        calls += 1
        return IngestionResult(
            source_id="bytes",
            document_key="logical",
            stored_ids=("parent",),
            attachment_results=(
                IngestionResult(
                    source_id="attachment",
                    document_key="attachment-logical",
                    stored_ids=("attachment-vector",),
                ),
            ),
            status=IngestionStatus.PARTIAL,
        )

    summaries = [
        ingest_dataset_resumable(
            Endpoint(),
            collection_name="sample",
            profile="local",
            checkpoint_path=tmp_path / "checkpoint.jsonl",
            ingest=ingest,
        )
        for _ in range(2)
    ]

    assert calls == 2
    assert all(summary.partial_documents == ("source",) for summary in summaries)
    assert all(summary.stored_vectors == 2 for summary in summaries)


def test_every_formatted_retrieval_result_redacts_secrets():
    rendered = format_documents(
        [
            Document(
                page_content="api_key=super-secret-value",
                metadata={"source": "source.txt"},
            )
        ]
    )

    assert "super-secret-value" not in rendered
    assert "[REDACTED_SECRET]" in rendered


def test_usage_counter_includes_embeddings_and_generation():
    class Embeddings:
        def embed_documents(self, texts):
            return [[1.0] for _ in texts]

        def embed_query(self, text):
            return [1.0]

    counter = UsageCounter()
    embeddings = UsageTrackingEmbeddings(Embeddings())
    with track_usage(counter):
        embeddings.embed_query("q")
        embeddings.embed_documents(["a", "b"])
        counter.record_generation(
            GenerationResult(
                question="q",
                answer="a",
                model_calls=2,
                input_tokens=10,
                output_tokens=4,
            )
        )

    usage = counter.snapshot()
    assert usage.embedding_calls == 2
    assert usage.embedded_texts == 3
    assert usage.model_calls == 2
    assert usage.input_tokens == 10
    assert usage.output_tokens == 4


def test_complete_ingestion_rejects_attachment_failures():
    with pytest.raises(ValueError, match="Complete ingestion"):
        IngestionResult(
            source_id="source",
            document_key="document",
            stored_ids=("vector",),
            attachment_failures=(
                AttachmentFailure(
                    attachment="broken.pdf",
                    exception_type="ValueError",
                    message="invalid",
                ),
            ),
        )


def test_complete_ingestion_rejects_partial_children():
    partial_child = IngestionResult(
        source_id="child",
        document_key="child-document",
        stored_ids=(),
        status=IngestionStatus.PARTIAL,
    )
    with pytest.raises(ValueError, match="partial children"):
        IngestionResult(
            source_id="source",
            document_key="document",
            stored_ids=("vector",),
            attachment_results=(partial_child,),
        )


def test_query_result_rejects_ambiguous_or_invalid_states():
    with pytest.raises(ValueError, match="cannot also contain a value"):
        QueryResult(query="SELECT 1", value=[], refusal_reason="blocked")
    with pytest.raises(ValueError, match="attempts"):
        QueryResult(query="SELECT 1", attempts=0)


def test_generation_metadata_is_a_deeply_immutable_serializable_snapshot():
    source = {"tags": ["one"], "nested": {"score": 1}}
    result = GenerationResult(question="q", answer="a", metadata=source)
    source["tags"].append("two")
    source["nested"]["score"] = 2

    assert result.metadata is not None
    assert result.metadata["tags"] == ("one",)
    assert result.metadata["nested"]["score"] == 1
    with pytest.raises(TypeError):
        result.metadata["new"] = "value"
    assert asdict(result)["metadata"] == {
        "tags": ("one",),
        "nested": {"score": 1},
    }
