"""Structured model invocation with access to raw usage metadata."""

from collections.abc import Mapping
from typing import Any

from contracts import LanguageModel
from usage import record_model_response


def invoke_structured(
    llm: LanguageModel,
    schema: Any,
    prompt: str,
) -> Any:
    """Return parsed output while recording usage from the raw model message."""
    try:
        structured_llm = llm.with_structured_output(schema, include_raw=True)
    except TypeError:
        # Compatibility with lightweight/custom implementations that expose
        # the older one-argument surface.
        structured_llm = llm.with_structured_output(schema)

    response = structured_llm.invoke(prompt)
    if not isinstance(response, Mapping) or "parsed" not in response:
        record_model_response(response)
        return response

    raw = response.get("raw")
    if raw is not None:
        record_model_response(raw)
    parsing_error = response.get("parsing_error")
    if parsing_error is not None:
        raise parsing_error
    parsed = response.get("parsed")
    if parsed is None:
        raise ValueError("Structured model returned neither parsed output nor an error")
    return parsed
