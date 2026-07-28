"""SQL prompt templates: data, kept separate from retrieval logic.

Worked examples cover the shapes the plain schema description doesn't make
obvious on its own: a join, a GROUP BY/HAVING, and a date-range aggregation.
"""

from langchain_core.prompts import PromptTemplate

from prompting import get_prompt

SQL_PROMPT = PromptTemplate.from_template(get_prompt("sql_generate").user_template)
CORRECTION_PROMPT = PromptTemplate.from_template(get_prompt("sql_correct").user_template)
