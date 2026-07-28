"""Unit tests for the ingestion pipeline's document builders and safety checks.

These are pure unit tests: no network calls and no live database connection.
Vision/transcription paths are exercised only in their disabled (default)
state, since RAG_ENABLE_VISION / RAG_ENABLE_TRANSCRIPTION default to false.
"""

import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from langchain_core.documents import Document
from unstructured.documents.elements import NarrativeText, Title

from ingestion.builders.code import _split_oversized, code_documents
from ingestion.builders.email import _unique_attachment_path, email_documents
from ingestion.builders.media import media_document, video_frame_documents
from ingestion.builders.pdf_visual import pdf_visual_documents
from ingestion.builders.spreadsheet import spreadsheet_documents
from ingestion.builders.text import text_documents
from ingestion.builders.vision import visual_description_document
from ingestion.chunking import chunks_to_documents, create_chunks
from ingestion.storage.artifacts import store_binary_artifact, store_text_artifact
from ingestion.storage.raw import extract_archive, store_source
from ingestion.storage.vectors import _document_id, delete_stale_versions, get_connection_string


class ChunkingTests(unittest.TestCase):
    def test_chunks_to_documents_carries_modality_fields(self):
        elements = [Title("Section One"), NarrativeText("Body text for section one.")]
        chunks = create_chunks(elements)
        with tempfile.NamedTemporaryFile(suffix=".txt") as handle:
            handle.write(b"placeholder")
            handle.flush()
            documents = chunks_to_documents(chunks, source=handle.name, source_id="abc123")

        self.assertTrue(documents)
        for document in documents:
            self.assertEqual(document.metadata["modality"], "text")
            self.assertEqual(document.metadata["artifact_kind"], "text_chunk")
            self.assertEqual(document.metadata["representation"], "raw_text")
            self.assertEqual(document.metadata["source_id"], "abc123")

    def test_chunks_to_documents_drops_empty_chunks(self):
        class EmptyChunk:
            text = "   "
            metadata = None

        documents = chunks_to_documents([EmptyChunk()], source=__file__)
        self.assertEqual(documents, [])

    def test_plain_text_defaults_to_simple_chunking(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.txt"
            path.write_text("word " * 800)
            with mock.patch.dict(os.environ, {}, clear=True):
                documents = text_documents(path, {"source_id": "source"})

        self.assertGreater(len(documents), 1)
        self.assertTrue(
            all(document.metadata["chunking_strategy"] == "simple" for document in documents)
        )

    def test_recursive_chunking_is_selectable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.txt"
            path.write_text(("first paragraph\n\n" * 300) + "last paragraph")
            with mock.patch.dict(
                os.environ,
                {
                    "CHUNKING_STRATEGY": "recursive",
                    "CHUNK_MAX_CHARACTERS": "500",
                    "CHUNK_OVERLAP_CHARS": "50",
                },
                clear=True,
            ):
                documents = text_documents(path, {"source_id": "source"})

        self.assertGreater(len(documents), 1)
        self.assertTrue(
            all(document.metadata["chunking_strategy"] == "recursive" for document in documents)
        )

    def test_semantic_chunking_uses_embedding_boundaries(self):
        class FakeEmbeddings:
            def embed_documents(self, texts):
                return [[0.0, 1.0] if "Zulu" in text else [1.0, 0.0] for text in texts]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.txt"
            path.write_text("Alpha one. Alpha two. Zulu one. Zulu two.")
            with mock.patch.dict(
                os.environ,
                {
                    "CHUNKING_STRATEGY": "semantic",
                    "SEMANTIC_BREAKPOINT_PERCENTILE": "90",
                },
                clear=True,
            ):
                documents = text_documents(
                    path,
                    {"source_id": "source"},
                    embedding_model=FakeEmbeddings(),
                )

        self.assertEqual(len(documents), 2)
        self.assertTrue(
            all(document.metadata["chunking_strategy"] == "semantic" for document in documents)
        )

    def test_semantic_embedding_requests_are_batched(self):
        class FakeEmbeddings:
            def __init__(self):
                self.batch_sizes = []

            def embed_documents(self, texts):
                self.batch_sizes.append(len(texts))
                return [[1.0, float(index)] for index, _ in enumerate(texts)]

        embeddings = FakeEmbeddings()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.txt"
            path.write_text(" ".join(f"Sentence {i}." for i in range(9)))
            with mock.patch.dict(
                os.environ,
                {
                    "CHUNKING_STRATEGY": "semantic",
                    "SEMANTIC_EMBEDDING_BATCH_SIZE": "4",
                },
                clear=True,
            ):
                text_documents(
                    path,
                    {"source_id": "source"},
                    embedding_model=embeddings,
                )

        self.assertEqual(embeddings.batch_sizes, [4, 4, 1])


class SpreadsheetDocumentTests(unittest.TestCase):
    def test_csv_produces_markdown_table_with_table_modality(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            path.write_text("name,age\nAlice,30\nBob,25\n")
            with mock.patch(
                "ingestion.builders.spreadsheet.store_text_artifact",
                return_value={"artifact_id": "table-1"},
            ):
                documents = spreadsheet_documents(path, {"source_id": "src"})

        self.assertEqual(len(documents), 1)
        document = documents[0]
        self.assertIn("| name | age |", document.page_content)
        self.assertIn("| Alice | 30 |", document.page_content)
        self.assertEqual(document.metadata["modality"], "table")
        self.assertEqual(document.metadata["artifact_kind"], "spreadsheet_sheet")
        self.assertEqual(document.metadata["representation"], "table_markdown")

    def test_csv_chunks_rows_by_rows_per_chunk(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "big.csv"
            rows = ["h1,h2"] + [f"v{i},w{i}" for i in range(120)]
            path.write_text("\n".join(rows))
            with mock.patch(
                "ingestion.builders.spreadsheet.store_text_artifact",
                return_value={"artifact_id": "table-1"},
            ):
                documents = spreadsheet_documents(path, {"source_id": "src"}, rows_per_chunk=50)

        self.assertEqual(len(documents), 3)
        self.assertEqual(documents[0].metadata["row_start"], 2)
        self.assertEqual(documents[0].metadata["row_end"], 51)


class CodeDocumentTests(unittest.TestCase):
    def test_split_oversized_respects_line_boundaries(self):
        text = "\n".join(f"line {i}" for i in range(500))
        parts = _split_oversized(text, max_chars=100)
        self.assertGreater(len(parts), 1)
        self.assertEqual("".join(parts), text)
        for part in parts[:-1]:
            self.assertLessEqual(len(part), 100 + len("line 499\n"))  # boundary slack

    def test_split_oversized_hard_cuts_a_single_giant_line(self):
        # A minified/generated line with no newlines at all must still be
        # capped, not emitted whole as one oversized chunk.
        giant_line = "x" * 15000
        parts = _split_oversized(giant_line, max_chars=100)
        self.assertEqual("".join(parts), giant_line)
        for part in parts:
            self.assertLessEqual(len(part), 100)

    def test_python_function_below_cap_is_single_document(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mod.py"
            path.write_text("def small():\n    return 1\n")
            documents = code_documents(path, {"source_id": "src"})

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].metadata["symbol"], "small")
        self.assertEqual(documents[0].metadata["modality"], "code")
        self.assertNotIn("symbol_part", documents[0].metadata)

    def test_oversized_python_function_is_split(self):
        body_lines = "\n".join(f"    x{i} = {i}" for i in range(2000))
        source = f"def big():\n{body_lines}\n    return x0\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mod.py"
            path.write_text(source)
            documents = code_documents(path, {"source_id": "src"})

        self.assertGreater(len(documents), 1)
        self.assertEqual(documents[0].metadata["symbol_part"], 1)
        self.assertEqual(documents[0].metadata["symbol_part_count"], len(documents))
        for document in documents:
            self.assertLessEqual(len(document.page_content), 6000)

    def test_non_python_file_uses_regex_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mod.js"
            path.write_text(
                "function foo() {\n  return 1;\n}\n\nfunction bar() {\n  return 2;\n}\n"
            )
            documents = code_documents(path, {"source_id": "src"})

        symbols = {document.metadata["symbol"] for document in documents}
        self.assertEqual(symbols, {"foo", "bar"})


class EmailDocumentTests(unittest.TestCase):
    def _write_eml(self, path, attachment_names):
        import email.mime.application
        import email.mime.multipart
        import email.mime.text

        message = email.mime.multipart.MIMEMultipart()
        message["Subject"] = "Test subject"
        message["From"] = "a@example.com"
        message["To"] = "b@example.com"
        message.attach(email.mime.text.MIMEText("Hello body", "plain"))
        for name in attachment_names:
            part = email.mime.application.MIMEApplication(b"payload-bytes", Name=name)
            part["Content-Disposition"] = f'attachment; filename="{name}"'
            message.attach(part)
        path.write_bytes(message.as_bytes())

    def test_email_document_has_email_modality(self):
        with tempfile.TemporaryDirectory() as directory:
            eml_path = Path(directory) / "msg.eml"
            self._write_eml(eml_path, [])
            documents, attachments = email_documents(
                eml_path, {"source_id": "src"}, Path(directory) / "attachments"
            )

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].metadata["modality"], "text")
        self.assertEqual(documents[0].metadata["artifact_kind"], "email_message")
        self.assertIn("Hello body", documents[0].page_content)
        self.assertEqual(attachments, [])

    def test_same_named_attachments_do_not_overwrite_each_other(self):
        with tempfile.TemporaryDirectory() as directory:
            eml_path = Path(directory) / "msg.eml"
            self._write_eml(eml_path, ["report.txt", "report.txt"])
            _, attachments = email_documents(
                eml_path, {"source_id": "src"}, Path(directory) / "attachments"
            )

            self.assertEqual(len(attachments), 2)
            self.assertEqual(len({a.name for a in attachments}), 2)
            for attachment in attachments:
                self.assertTrue(attachment.exists())


class UniqueAttachmentPathTests(unittest.TestCase):
    def test_returns_original_path_when_free(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _unique_attachment_path(Path(directory), "file.txt")
            self.assertEqual(path.name, "file.txt")

    def test_appends_suffix_on_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "file.txt").write_text("existing")
            path = _unique_attachment_path(Path(directory), "file.txt")
            self.assertEqual(path.name, "file-1.txt")


class VisualAndMediaGatingTests(unittest.TestCase):
    """Vision/transcription are opt-in; confirm they no-op cleanly when unset."""

    def setUp(self):
        os.environ.pop("RAG_ENABLE_VISION", None)
        os.environ.pop("RAG_ENABLE_TRANSCRIPTION", None)

    def test_visual_description_document_disabled_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "img.png"
            path.write_bytes(b"not-a-real-png")
            self.assertIsNone(visual_description_document(path, {"source_id": "src"}))

    def test_media_document_returns_empty_list_when_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.mp3"
            path.write_bytes(b"not-real-audio")
            self.assertEqual(media_document(path, {"source_id": "src"}), [])

    def test_video_frame_documents_returns_empty_list_when_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.mp4"
            path.write_bytes(b"not-real-video")
            self.assertEqual(video_frame_documents(path, {"source_id": "src"}), [])


class PdfVisualDocumentTests(unittest.TestCase):
    def test_ocr_failure_does_not_store_placeholder_text(self):
        class FakeElementMetadata:
            def __init__(self, **kwargs):
                for key, value in kwargs.items():
                    setattr(self, key, value)

        class FakeImage:
            __name__ = "Image"

            def __init__(self, metadata):
                self.metadata = metadata

        FakeImage.__name__ = "Image"

        class FakeChunkMetadata:
            def __init__(self, orig_elements):
                self.orig_elements = orig_elements

        class FakeChunk:
            def __init__(self, orig_elements):
                self.metadata = FakeChunkMetadata(orig_elements)

        import base64

        # Not valid image bytes -> PIL.Image.open raises -> ocr_text becomes ""
        bad_payload = base64.b64encode(b"not-a-real-image").decode()
        element = FakeImage(FakeElementMetadata(page_number=1, image_base64=bad_payload))
        type(element).__name__ = "Image"
        chunk = FakeChunk([element])

        os.environ.pop("RAG_ENABLE_VISION", None)  # keep vision disabled too
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict(os.environ, {"RAG_ARTIFACT_STORE": str(Path(directory) / "artifacts")}),
        ):
            documents = pdf_visual_documents([chunk], {"source_id": "src"})

        # No OCR-failure placeholder and no vision doc (vision disabled) -> nothing stored.
        self.assertEqual(documents, [])


class StoreIdTests(unittest.TestCase):
    def test_same_source_and_ordinal_is_deterministic(self):
        document = Document(page_content="hello", metadata={"source_id": "abc"})
        self.assertEqual(_document_id(document, 0), _document_id(document, 0))

    def test_different_ordinals_do_not_collide(self):
        doc_a = Document(page_content="same text", metadata={"source_id": "abc"})
        doc_b = Document(page_content="same text", metadata={"source_id": "abc"})
        self.assertNotEqual(_document_id(doc_a, 0), _document_id(doc_b, 1))

    def test_different_sources_do_not_collide(self):
        doc_a = Document(page_content="hello", metadata={"source_id": "abc"})
        doc_b = Document(page_content="hello", metadata={"source_id": "xyz"})
        self.assertNotEqual(_document_id(doc_a, 0), _document_id(doc_b, 0))


class SourceStoreTests(unittest.TestCase):
    def test_store_source_dedupes_identical_content(self):
        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory) / "note.txt"
            original.write_text("same content")
            with mock.patch.dict(os.environ, {"RAG_RAW_STORE": str(Path(directory) / "raw")}):
                source_id_1, path_1 = store_source(original)
                source_id_2, path_2 = store_source(original)
        self.assertEqual(source_id_1, source_id_2)
        self.assertEqual(path_1, path_2)

    def test_zip_slip_entries_are_not_extracted_outside_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            zip_path = Path(directory) / "evil.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("../../escaped.txt", "should not escape")
                archive.writestr("safe.txt", "fine")
            destination = Path(directory) / "extracted"
            extracted = extract_archive(zip_path, destination)

        names = {path.name for path in extracted}
        self.assertIn("safe.txt", names)
        self.assertNotIn("escaped.txt", names)
        self.assertFalse((Path(directory) / "escaped.txt").exists())


class ArtifactStoreTests(unittest.TestCase):
    def test_binary_artifact_is_content_addressed_and_persisted_outside_metadata(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict(os.environ, {"RAG_ARTIFACT_STORE": str(Path(directory) / "artifacts")}),
        ):
            first = store_binary_artifact(
                b"image-bytes", "source-1", "pdf_embedded_image", ".png", "image/png"
            )
            second = store_binary_artifact(
                b"image-bytes", "source-1", "pdf_embedded_image", ".png", "image/png"
            )

            self.assertEqual(first, second)
            self.assertEqual(Path(first["artifact_uri"]).read_bytes(), b"image-bytes")
            self.assertNotIn("image-bytes", first.values())

    def test_table_html_is_persisted_as_an_artifact(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict(os.environ, {"RAG_ARTIFACT_STORE": str(Path(directory) / "artifacts")}),
        ):
            artifact = store_text_artifact(
                "<table><tr><td>Q2</td></tr></table>", "source-1", "pdf_table"
            )

            self.assertEqual(artifact["artifact_mime_type"], "text/html")
            self.assertEqual(
                Path(artifact["artifact_uri"]).read_text(), "<table><tr><td>Q2</td></tr></table>"
            )


class PipelineEndToEndTests(unittest.TestCase):
    """Drives ingest_file for real, stubbing only the network-facing
    store/delete calls, so a bad metadata merge (like a duplicate 'source'
    kwarg) fails here instead of only at ingestion time in production."""

    def test_default_path_ingests_a_markdown_file_without_error(self):
        import importlib

        import ingestion.ingest as pipeline_module
        import ingestion.storage.raw as source_store_module

        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / "note.md"
            src.write_text("# Title\n\nSome body content.\n")

            captured = {}

            fake_ids = ["fake-id-0"]

            def fake_store(documents, collection_name="rag_docs"):
                captured["documents"] = documents
                captured["store_called_before_delete"] = "deleted_call" not in captured
                return fake_ids[: len(documents)]

            def fake_delete(collection_name, document_key, keep_ids):
                captured["deleted_call"] = (collection_name, document_key, keep_ids)
                return 0

            with mock.patch.dict(os.environ, {"RAG_RAW_STORE": str(Path(directory) / "raw")}):
                importlib.reload(source_store_module)
                importlib.reload(pipeline_module)
                with (
                    mock.patch.object(pipeline_module, "store_documents", fake_store),
                    mock.patch.object(pipeline_module, "delete_stale_versions", fake_delete),
                ):
                    pipeline_module.ingest_file(str(src), collection_name="rag_docs_test")

            self.assertEqual(len(captured["documents"]), 1)
            metadata = captured["documents"][0].metadata
            self.assertEqual(metadata["source_name"], "note.md")
            self.assertIn("document_key", metadata)
            self.assertIn("source_id", metadata)
            # store_documents must run (and succeed) before delete_stale_versions,
            # so a storage failure never deletes the still-valid prior version.
            self.assertTrue(captured["store_called_before_delete"])
            self.assertEqual(captured["deleted_call"][2], fake_ids)

    def test_archive_members_with_same_name_in_different_folders_get_distinct_document_keys(self):
        import importlib

        import ingestion.ingest as pipeline_module
        import ingestion.storage.raw as source_store_module

        with tempfile.TemporaryDirectory() as directory:
            zip_path = Path(directory) / "bundle.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("sub1/dup.txt", "content from sub1")
                archive.writestr("sub2/dup.txt", "content from sub2")

            stored_metadata = []

            def fake_store(documents, collection_name="rag_docs"):
                stored_metadata.extend(document.metadata for document in documents)
                return [f"fake-id-{i}" for i in range(len(documents))]

            def fake_delete(collection_name, document_key, keep_ids):
                return 0

            with mock.patch.dict(os.environ, {"RAG_RAW_STORE": str(Path(directory) / "raw")}):
                importlib.reload(source_store_module)
                importlib.reload(pipeline_module)
                with (
                    mock.patch.object(pipeline_module, "store_documents", fake_store),
                    mock.patch.object(pipeline_module, "delete_stale_versions", fake_delete),
                ):
                    pipeline_module.ingest_file(str(zip_path), collection_name="rag_docs_test")

            document_keys = {
                m["document_key"] for m in stored_metadata if m["source_name"] == "dup.txt"
            }
            # Both archive members are named dup.txt but live in different
            # subfolders -- each must get its own logical identity, not
            # collide onto the shared "identity::dup.txt" document_id.
            self.assertEqual(len(document_keys), 2)

        importlib.reload(source_store_module)
        importlib.reload(pipeline_module)

        importlib.reload(source_store_module)
        importlib.reload(pipeline_module)


class VectorStoreTests(unittest.TestCase):
    def test_get_connection_string_forces_psycopg_dialect(self):
        with mock.patch.dict(os.environ, {"DATABASE_URL": "postgresql://user:pw@host/db"}):
            self.assertTrue(get_connection_string().startswith("postgresql+psycopg://"))

    def test_delete_stale_versions_short_circuits_without_document_key(self):
        # No document_key means no DB connection should even be attempted.
        self.assertEqual(delete_stale_versions("rag_docs", "", keep_ids=["abc"]), 0)


if __name__ == "__main__":
    unittest.main()
