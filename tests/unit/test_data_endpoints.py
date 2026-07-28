import json
import tempfile
import unittest
from pathlib import Path

from data_sources.financebench import FinanceBenchEndpoint
from data_sources.jsonl import JsonlDatasetEndpoint


class DatasetEndpointTests(unittest.TestCase):
    def test_canonical_jsonl_endpoint_resolves_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "documents.jsonl").write_text(
                json.dumps(
                    {
                        "document_id": "annual-report",
                        "uri": "annual-report.pdf",
                        "media_type": "application/pdf",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (root / "examples.jsonl").write_text(
                json.dumps(
                    {
                        "example_id": "q1",
                        "question": "What changed?",
                        "answers": ["Revenue"],
                        "answerable": True,
                        "document_ids": ["annual-report"],
                        "evidence": [
                            {
                                "document_id": "annual-report",
                                "page_number": 4,
                            }
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            manifest = JsonlDatasetEndpoint(
                dataset_id="sample",
                version="1",
                documents_uri=root / "documents.jsonl",
                examples_uri=root / "examples.jsonl",
            ).load_manifest()

            self.assertEqual(manifest.dataset_id, "sample")
            self.assertEqual(
                manifest.documents[0].uri,
                str((root / "annual-report.pdf").resolve()),
            )
            self.assertEqual(manifest.examples[0].evidence[0].page_number, 4)

    def test_financebench_adapter_normalizes_zero_based_pages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            questions = root / "questions.jsonl"
            questions.write_text(
                json.dumps(
                    {
                        "financebench_id": "fb-1",
                        "doc_name": "report-2023",
                        "question": "What was revenue?",
                        "answer": "$10 million",
                        "evidence": [
                            {
                                "evidence_doc_name": "report-2023",
                                "evidence_page_num": 6,
                                "evidence_text": "Revenue was $10 million.",
                            }
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            manifest = FinanceBenchEndpoint(questions, root / "pdfs").load_manifest()

            self.assertEqual(manifest.examples[0].evidence[0].page_number, 7)
            self.assertEqual(manifest.examples[0].answer_type, "numeric")
            self.assertTrue(manifest.documents[0].uri.endswith("report-2023.pdf"))


if __name__ == "__main__":
    unittest.main()
