"""Dataset-aware, versioned prompt routing."""

from prompt_router.contracts import (
    PromptRole,
    PromptRouteContext,
    PromptTask,
    ResolvedPrompt,
)
from prompt_router.router import DEFAULT_PROMPT_ROUTER, PromptRouter, resolve_prompt

__all__ = [
    "DEFAULT_PROMPT_ROUTER",
    "PromptRole",
    "PromptRouteContext",
    "PromptRouter",
    "PromptTask",
    "ResolvedPrompt",
    "resolve_prompt",
]
