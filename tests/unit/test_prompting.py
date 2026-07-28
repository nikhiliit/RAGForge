"""Tests for the general-purpose prompt registry."""

import unittest

from langchain_core.documents import Document

from generation.prompts import build_human_message
from prompting import get_prompt, prompt_manifest


class PromptRegistryTests(unittest.TestCase):
    def test_generation_prompt_is_grounded(self):
        prompt = get_prompt("generation")
        self.assertEqual(prompt.prompt_id, "general.generation.grounded")
        self.assertIn("ONLY the provided documents", prompt.system_template)

    def test_unknown_task_and_missing_variable_fail_early(self):
        with self.assertRaises(KeyError):
            get_prompt("missing")
        with self.assertRaisesRegex(ValueError, "documents"):
            get_prompt("generation").render_user(question="q", scope_context="")

    def test_manifest_records_identity_version_and_hash(self):
        manifest = prompt_manifest(("generation", "hyde"))
        self.assertEqual(manifest["generation"]["id"], "general.generation.grounded")
        self.assertEqual(manifest["generation"]["version"], "1.1.0")
        self.assertEqual(len(manifest["generation"]["sha256"]), 64)

    def test_human_message_contains_question_source_and_document(self):
        message = build_human_message(
            "What is the date?",
            [Document(page_content="Date: 7/1/98", metadata={"source": "note.pdf"})],
        )
        self.assertIn("What is the date?", message.content)
        self.assertIn("note.pdf", message.content)
        self.assertIn("Date: 7/1/98", message.content)


if __name__ == "__main__":
    unittest.main()
