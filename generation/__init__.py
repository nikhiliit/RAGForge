"""Grounded generation primitives."""

from importlib import import_module

__all__ = [
    "build_human_message",
    "format_documents",
    "generate_answer",
    "get_generation_agent",
    "run_generation_agent",
]

_EXPORTS = {
    "build_human_message": ("generation.prompts", "build_human_message"),
    "format_documents": ("generation.prompts", "format_documents"),
    "get_generation_agent": ("generation.agent", "get_generation_agent"),
    "generate_answer": ("generation.agent", "generate_answer"),
    "run_generation_agent": ("generation.agent", "run_generation_agent"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module_name, attribute = _EXPORTS[name]
    return getattr(import_module(module_name), attribute)
