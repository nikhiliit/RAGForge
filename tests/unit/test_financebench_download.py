import json
import tempfile
import unittest
from pathlib import Path

from data_sources.financebench_download import (
    download_financebench,
    validate_financebench_files,
)


class FinanceBenchDownloadTests(unittest.TestCase):
    def test_downloads_and_validates_linked_pdfs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_pdf = root / "source.pdf"
            source_pdf.write_bytes(b"%PDF-1.7\nsample")
            questions = root / "questions.jsonl"
            questions.write_text(
                json.dumps(
                    {
                        "financebench_id": "q1",
                        "doc_name": "report",
                        "doc_link": source_pdf.as_uri(),
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            result = download_financebench(
                questions,
                root / "pdfs",
                workers=1,
            )
            examples, documents, invalid = validate_financebench_files(
                questions,
                root / "pdfs",
            )

            self.assertEqual(result.downloaded, 1)
            self.assertEqual(examples, 1)
            self.assertEqual(documents, 1)
            self.assertEqual(invalid, ())


if __name__ == "__main__":
    unittest.main()
