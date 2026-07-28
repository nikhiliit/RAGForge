"""Deterministic registry for the library's general-purpose prompts."""

import prompting.templates as t
from prompting.spec import PromptSpec


def _spec(prompt_id, task, user, *, system=None, version="1.0.0"):
    return PromptSpec(prompt_id, version, task, user, system)


_SPECS = [
    _spec(
        "general.generation.grounded",
        "generation",
        t.GENERAL_GENERATION_USER,
        system=t.GENERAL_GENERATION_SYSTEM,
        version="1.1.0",
    ),
    _spec("general.hyde", "hyde", t.HYDE_GENERAL),
    _spec("general.multi_query", "multi_query", t.MULTI_QUERY_GENERAL),
    _spec("general.decomposition", "decomposition", t.DECOMPOSITION_GENERAL),
    _spec("general.step_back", "step_back", t.STEP_BACK_GENERAL),
    _spec("general.refine_filter", "refine_filter", t.REFINE_FILTER_GENERAL),
    _spec("general.refine_extract", "refine_extract", t.REFINE_EXTRACT_GENERAL),
    _spec("general.sql_generate", "sql_generate", t.SQL_GENERATE),
    _spec("general.sql_correct", "sql_correct", t.SQL_CORRECT),
    _spec("general.cypher_generate", "cypher_generate", t.CYPHER_GENERATE),
    _spec("general.cypher_correct", "cypher_correct", t.CYPHER_CORRECT),
]

_BY_TASK = {spec.task: spec for spec in _SPECS}

if len(_BY_TASK) != len(_SPECS):
    raise RuntimeError("Duplicate prompt task")


def get_prompt(task):
    try:
        return _BY_TASK[task]
    except KeyError as exc:
        raise KeyError(f"No prompt registered for task '{task}'") from exc


def prompt_manifest(tasks):
    return {task: get_prompt(task).manifest_entry() for task in tasks}
