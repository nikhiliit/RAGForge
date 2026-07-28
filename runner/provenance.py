"""Experiment provenance captured with every ablation record."""

import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from fingerprints import configuration_fingerprint
from prompting.registry import prompt_manifest


def _package_version() -> str:
    try:
        return version("ragforge-modules")
    except PackageNotFoundError:
        return "0.1.0+source"


def _code_revision() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def build_provenance(
    *,
    dataset_id: str,
    dataset_version: str,
    runtime: Any = None,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tasks = (
        "generation",
        "hyde",
        "multi_query",
        "decomposition",
        "step_back",
        "refine_filter",
        "refine_extract",
    )
    runtime_payload = (
        runtime.as_dict()
        if runtime is not None and hasattr(runtime, "as_dict")
        else {"profile": str(runtime)}
        if runtime is not None
        else {}
    )
    payload = {
        "schema_version": "1.1",
        "dataset": {"id": dataset_id, "version": dataset_version},
        "package_version": _package_version(),
        "code_revision": _code_revision(),
        "python_version": platform.python_version(),
        "runtime": runtime_payload,
        "parameters": dict(parameters or {}),
        "prompts": prompt_manifest(tasks),
    }
    payload["configuration_fingerprint"] = configuration_fingerprint(
        {
            "dataset": payload["dataset"],
            "runtime": payload["runtime"],
            "parameters": payload["parameters"],
            "prompts": payload["prompts"],
        }
    )
    return payload
