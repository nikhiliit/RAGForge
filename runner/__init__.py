"""Ingestion and ablation runners."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from data_sources.ingestion import (
        ingest_dataset,
        ingest_dataset_resumable,
    )
    from runner.ablation import AblationRunner

__all__ = [
    "AblationRunner",
    "ingest_dataset",
    "ingest_dataset_resumable",
]

_EXPORTS = {
    "AblationRunner": ("runner.ablation", "AblationRunner"),
    "ingest_dataset": ("data_sources.ingestion", "ingest_dataset"),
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
