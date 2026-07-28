"""Cypher prompt templates: data, kept separate from retrieval logic.

The two examples cover the multi-hop shapes a schema-only prompt has no
template for: a 2-hop co-star pattern, and matching the same node across
two different relationship types (actor who also directed).
"""

from langchain_core.prompts import PromptTemplate

from prompting import get_prompt

CYPHER_PROMPT = PromptTemplate.from_template(get_prompt("cypher_generate").user_template)
CORRECTION_PROMPT = PromptTemplate.from_template(get_prompt("cypher_correct").user_template)
