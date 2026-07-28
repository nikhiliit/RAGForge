import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from contracts import IngestionResult
from data_sources.contracts import DatasetManifest, SourceDocument
from data_sources.ingestion import ingest_dataset_resumable


class StubEndpoint:
    def __init__(self, document: SourceDocument) -> None:
        self.document = document

    def load_manifest(self) -> DatasetManifest:
        return DatasetManifest(
            dataset_id="sample",
            version="1",
            documents=(self.document,),
            examples=(),
        )


class ResumableIngestionTests(unittest.TestCase):
    def test_skips_a_successful_unchanged_document(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "report.pdf"
            source.write_bytes(b"%PDF-1.7\nsample")
            endpoint = StubEndpoint(
                SourceDocument(
                    document_id="report",
                    uri=str(source),
                    display_name="Report",
                    media_type="application/pdf",
                )
            )
            calls = []

            def ingest(path, **kwargs):
                calls.append((path, kwargs))
                return IngestionResult(
                    source_id="source",
                    document_key="document",
                    stored_ids=("one", "two"),
                )

            first = ingest_dataset_resumable(
                endpoint,
                collection_name="sample",
                profile="local",
                checkpoint_path=root / "checkpoint.jsonl",
                ingest=ingest,
            )
            second = ingest_dataset_resumable(
                endpoint,
                collection_name="sample",
                profile="local",
                checkpoint_path=root / "checkpoint.jsonl",
                ingest=ingest,
            )

            self.assertEqual(first.completed_documents, 1)
            self.assertEqual(first.stored_vectors, 2)
            self.assertEqual(second.skipped_documents, 1)
            self.assertEqual(len(calls), 1)

    def test_embedding_change_does_not_reuse_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "report.txt"
            source.write_text("sample", encoding="utf-8")
            endpoint = StubEndpoint(
                SourceDocument(
                    document_id="report",
                    uri=str(source),
                    display_name="Report",
                    media_type="text/plain",
                )
            )
            calls = []

            def ingest(path, **kwargs):
                calls.append((path, kwargs))
                return IngestionResult(
                    source_id="source",
                    document_key="document",
                    stored_ids=("one",),
                )

            for model_name in ("old-embedding", "new-embedding"):
                ingest_dataset_resumable(
                    endpoint,
                    collection_name="sample",
                    profile="local",
                    checkpoint_path=root / "checkpoint.jsonl",
                    embedding_model=SimpleNamespace(model_name=model_name),
                    ingest=ingest,
                )

            self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
