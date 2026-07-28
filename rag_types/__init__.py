"""Query-transformation strategies."""

from importlib import import_module

TRANSFORMATIONS = {
    "direct": "rag_types.direct",
    "multi_query": "rag_types.multi_query",
    "hyde": "rag_types.hyde",
    "decomposition": "rag_types.decomposition",
    "step_back": "rag_types.step_back",
    "rag_fusion": "rag_types.rag_fusion",
}


def get_transformation(name):
    try:
        module_name = TRANSFORMATIONS[name]
    except KeyError as exc:
        choices = ", ".join(TRANSFORMATIONS)
        raise ValueError(f"Unknown transformation '{name}'. Choose from: {choices}") from exc
    return import_module(module_name).run


__all__ = ["TRANSFORMATIONS", "get_transformation"]
