"""Dataset contracts, adapters, acquisition, and ingestion."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from data_sources.beir import BeirEndpoint
    from data_sources.contracts import (
        DatasetEndpoint,
        DatasetManifest,
        EvaluationExample,
        EvidenceReference,
        SourceDocument,
    )
    from data_sources.financebench import FinanceBenchEndpoint
    from data_sources.finqa import FinQaEndpoint
    from data_sources.hotpotqa import HotpotQaEndpoint
    from data_sources.ingestion import ingest_dataset_resumable
    from data_sources.jsonl import JsonlDatasetEndpoint
    from data_sources.kilt import KiltNaturalQuestionsEndpoint
    from data_sources.twowiki import TwoWikiEndpoint

__all__ = [
    "BeirEndpoint",
    "DatasetEndpoint",
    "DatasetManifest",
    "EvaluationExample",
    "EvidenceReference",
    "FinanceBenchEndpoint",
    "FinQaEndpoint",
    "HotpotQaEndpoint",
    "JsonlDatasetEndpoint",
    "KiltNaturalQuestionsEndpoint",
    "SourceDocument",
    "TwoWikiEndpoint",
    "ingest_dataset_resumable",
]

_EXPORTS = {
    "BeirEndpoint": ("data_sources.beir", "BeirEndpoint"),
    "DatasetEndpoint": ("data_sources.contracts", "DatasetEndpoint"),
    "DatasetManifest": ("data_sources.contracts", "DatasetManifest"),
    "EvaluationExample": ("data_sources.contracts", "EvaluationExample"),
    "EvidenceReference": ("data_sources.contracts", "EvidenceReference"),
    "FinanceBenchEndpoint": ("data_sources.financebench", "FinanceBenchEndpoint"),
    "FinQaEndpoint": ("data_sources.finqa", "FinQaEndpoint"),
    "HotpotQaEndpoint": ("data_sources.hotpotqa", "HotpotQaEndpoint"),
    "JsonlDatasetEndpoint": ("data_sources.jsonl", "JsonlDatasetEndpoint"),
    "KiltNaturalQuestionsEndpoint": (
        "data_sources.kilt",
        "KiltNaturalQuestionsEndpoint",
    ),
    "SourceDocument": ("data_sources.contracts", "SourceDocument"),
    "TwoWikiEndpoint": ("data_sources.twowiki", "TwoWikiEndpoint"),
    "ingest_dataset_resumable": (
        "data_sources.ingestion",
        "ingest_dataset_resumable",
    ),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module_name, attribute = _EXPORTS[name]
    return getattr(import_module(module_name), attribute)
