import tempfile
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from ingestion.storage.chroma_vectors import (
    delete_stale_versions,
    get_all_documents,
    get_retriever,
    store_documents,
)
from models.embeddings import get_embedding_model
from models.llm import get_llm
from models.runtime import get_runtime_profile


class RuntimeProfileTests(unittest.TestCase):
    def test_profiles_select_complete_api_and_local_stacks(self):
        api = get_runtime_profile("api_pg_openai")
        local = get_runtime_profile("local_chroma_qwen")
        cloud = get_runtime_profile("cloud_a100_qwen")

        self.assertEqual(
            (api.vector_backend, api.embedding_backend, api.llm_backend),
            ("pgvector", "openai", "openai"),
        )
        self.assertEqual(
            (local.vector_backend, local.embedding_backend, local.llm_backend),
            ("chroma", "vllm", "vllm"),
        )
        self.assertEqual(
            (cloud.vector_backend, cloud.embedding_backend, cloud.llm_backend),
            ("chroma", "vllm", "vllm"),
        )
        self.assertTrue(local.embedding_base_url)
        self.assertTrue(cloud.llm_base_url)
        self.assertTrue(cloud.judge_base_url)
        self.assertNotEqual(cloud.llm_model, cloud.judge_model)

    def test_local_profile_uses_requested_qwen_models(self):
        with patch.dict("os.environ", {}, clear=True):
            profile = get_runtime_profile("local_chroma_qwen")

        self.assertEqual(profile.llm_model, "Qwen/Qwen3-14B")
        self.assertEqual(
            profile.embedding_model,
            "Qwen/Qwen3-VL-Embedding-2B",
        )

    def test_local_factories_build_vllm_models(self):
        profile = get_runtime_profile("local_chroma_qwen")
        embedding = get_embedding_model(profile)
        with patch("models.llm.ChatOpenAI") as chat:
            get_llm(profile=profile)

        self.assertEqual(embedding.model_name, profile.embedding_model)
        self.assertEqual(embedding.endpoint, "http://localhost:8001/v2/embed")
        self.assertEqual(chat.call_args.kwargs["model"], profile.llm_model)

    def test_cloud_profile_builds_vllm_embedding_and_chat_models(self):
        profile = get_runtime_profile("cloud_a100_qwen")
        embedding = get_embedding_model(profile)
        with patch("models.llm.ChatOpenAI") as chat:
            get_llm(profile=profile)
            get_llm(profile=profile, role="judge")

        self.assertEqual(embedding.model_name, profile.embedding_model)
        generation_call, judge_call = chat.call_args_list
        self.assertEqual(generation_call.kwargs["model"], profile.llm_model)
        self.assertEqual(generation_call.kwargs["base_url"], profile.llm_base_url)
        self.assertEqual(judge_call.kwargs["model"], profile.judge_model)
        self.assertEqual(judge_call.kwargs["base_url"], profile.judge_base_url)
        self.assertEqual(judge_call.kwargs["api_key"], "EMPTY")


class ChromaBackendTests(unittest.TestCase):
    def test_persistent_store_supports_scope_retrieval_and_stale_cleanup(self):
        embedding = DeterministicFakeEmbedding(size=16)
        documents = [
            Document(
                page_content="Delaware governing law",
                metadata={"document_key": "a", "source_id": "a1"},
            ),
            Document(
                page_content="Company A and Company B",
                metadata={"document_key": "a", "source_id": "a2"},
            ),
            Document(
                page_content="California governing law",
                metadata={"document_key": "b", "source_id": "b1"},
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            ids = store_documents(documents, "cuad_local_test", embedding, directory)
            scoped = get_all_documents("cuad_local_test", {"document_key": "a"}, directory)
            retriever = get_retriever(
                "cuad_local_test", 5, embedding, {"document_key": "a"}, directory
            )
            retrieved = retriever.invoke("governing law")
            deleted = delete_stale_versions("cuad_local_test", "a", [ids[0]], embedding, directory)
            remaining = get_all_documents("cuad_local_test", {"document_key": "a"}, directory)

        self.assertEqual(len(scoped), 2)
        self.assertTrue(retrieved)
        self.assertTrue(all(document.metadata["document_key"] == "a" for document in retrieved))
        self.assertEqual(deleted, 1)
        self.assertEqual(
            [document.page_content for document in remaining], ["Delaware governing law"]
        )


if __name__ == "__main__":
    unittest.main()
