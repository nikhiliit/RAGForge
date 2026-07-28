"""Settings and contract unit tests."""

import os
from unittest.mock import patch

import pytest

from contracts import GenerationResult, QueryResult
from exceptions import ConfigurationError
from settings import AppSettings, IngestionSettings


def test_settings_are_read_at_call_time():
    with patch.dict(
        os.environ,
        {"RAG_PROFILE": "local_chroma_qwen", "RAG_MAX_DEPTH": "7"},
    ):
        assert AppSettings.from_env().rag_profile == "local_chroma_qwen"
        assert IngestionSettings.from_env().max_depth == 7


def test_invalid_integer_setting_has_a_domain_error():
    with (
        patch.dict(os.environ, {"RAG_MAX_DEPTH": "invalid"}),
        pytest.raises(ConfigurationError),
    ):
        IngestionSettings.from_env()


def test_invalid_chunking_strategy_has_a_domain_error():
    with (
        patch.dict(os.environ, {"CHUNKING_STRATEGY": "unknown"}),
        pytest.raises(ConfigurationError),
    ):
        IngestionSettings.from_env()


def test_public_results_are_typed():
    generation = GenerationResult(question="q", answer="a")
    query = QueryResult(query="SELECT 1", value=[{"value": 1}])

    assert generation.answer == "a"
    assert query.query == "SELECT 1"
    assert not query.refused
