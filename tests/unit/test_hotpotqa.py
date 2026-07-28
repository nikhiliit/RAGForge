import json
import tempfile
import unittest
from pathlib import Path

from data_sources.hotpotqa import DEFAULT_HOTPOTQA_URL, HotpotQaEndpoint


class HotpotQaEndpointTests(unittest.TestCase):
    def test_default_download_uses_https(self):
        self.assertTrue(DEFAULT_HOTPOTQA_URL.startswith("https://"))

    def test_materializes_global_txt_corpus_and_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "hotpot.json"
            dataset.write_text(
                json.dumps(
                    [
                        {
                            "_id": "q1",
                            "question": "Which publication started first?",
                            "answer": "Alpha",
                            "type": "comparison",
                            "level": "hard",
                            "supporting_facts": [
                                ["Alpha", 0],
                                ["Beta", 0],
                            ],
                            "context": [
                                ["Alpha", ["Alpha began in 1901."]],
                                ["Beta", ["Beta began in 1950."]],
                                ["Distractor", ["Unrelated text."]],
                            ],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            endpoint = HotpotQaEndpoint(
                dataset,
                root / "documents",
                limit=None,
            )

            preparation = endpoint.materialize()
            manifest = endpoint.load_manifest()
            example = manifest.examples[0]

            self.assertEqual(preparation.documents, 3)
            self.assertEqual(len(manifest.documents), 3)
            self.assertEqual(
                {item.document_id for item in example.evidence},
                {"Alpha", "Beta"},
            )
            self.assertEqual(endpoint.validate_files(), ())
            self.assertTrue(
                all(Path(document.uri).suffix == ".txt" for document in manifest.documents)
            )
            Path(manifest.documents[0].uri).write_text(
                "changed",
                encoding="utf-8",
            )
            self.assertIn(
                manifest.documents[0].document_id,
                endpoint.validate_files(),
            )

    def test_selection_is_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [
                {
                    "_id": f"q{index}",
                    "question": f"Question {index}",
                    "answer": "yes",
                    "supporting_facts": [[f"Doc {index}", 0]],
                    "context": [[f"Doc {index}", [f"Evidence {index}."]]],
                }
                for index in range(5)
            ]
            dataset = root / "hotpot.json"
            dataset.write_text(json.dumps(rows), encoding="utf-8")

            first = HotpotQaEndpoint(dataset, root / "one", limit=2, seed=7)
            second = HotpotQaEndpoint(dataset, root / "two", limit=2, seed=7)

            self.assertEqual(
                [item.example_id for item in first.load_manifest().examples],
                [item.example_id for item in second.load_manifest().examples],
            )


if __name__ == "__main__":
    unittest.main()
