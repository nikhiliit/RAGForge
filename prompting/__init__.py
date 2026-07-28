"""Versioned, general-purpose prompt registry."""

from prompting.registry import get_prompt, prompt_manifest
from prompting.spec import PromptSpec

__all__ = ["PromptSpec", "get_prompt", "prompt_manifest"]
