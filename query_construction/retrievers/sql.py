"""Text-to-SQL retrieval over the toy customers/products/orders tables.

Uses the rag_readonly Postgres role (SELECT only, scoped to these three
tables) so an LLM-generated query cannot write anything or see the
vectorstore/docstore tables living in the same database.

Prompt templates live in prompts/sql.py and the safety guard lives in
guards/sql.py, both as data/validation separate from this orchestration —
this file just wires them together with generate -> guard -> execute
retried through retry.py, and exposes the CLI.

Usage:
    python -m query_construction.retrievers.sql "How many orders were placed in June?"
"""

import argparse
import re

from langchain_community.utilities import SQLDatabase
from sqlalchemy import Engine, create_engine, text

from models.llm import get_llm
from query_construction import retry
from query_construction.guards.sql import select_only_error
from query_construction.prompts.sql import CORRECTION_PROMPT, SQL_PROMPT
from settings import AppSettings, integer, load_environment

TABLES = ["customers", "products", "orders"]


def get_engine() -> Engine:
    """Create the read-only engine that both introspection and execution share.

    SQLDatabase never exposes its engine publicly, so we own engine creation
    and hand the same engine to SQLDatabase rather than reaching into its
    private state for read-only transaction control.
    """
    load_environment()
    connection = AppSettings.from_env().readonly_database_url
    if not connection:
        raise OSError("READONLY_DATABASE_URL environment variable is not set.")

    # SQLAlchemy defaults postgresql:// to the psycopg2 dialect; force psycopg (v3).
    if connection.startswith("postgresql://"):
        connection = connection.replace("postgresql://", "postgresql+psycopg://", 1)

    return create_engine(connection)


def get_database(engine=None):
    return SQLDatabase(engine or get_engine(), include_tables=TABLES)


def clean_sql(sql_text):
    # Chat models sometimes wrap the query in a markdown fence, or echo the
    # "Question: ...\nSQLQuery:" template instead of just continuing with
    # the raw SQL. Strip both down to the bare statement.
    cleaned = sql_text.strip()
    cleaned = re.sub(r"^```sql\s*|```$", "", cleaned, flags=re.IGNORECASE | re.MULTILINE).strip()

    match = re.search(r"SQLQuery:\s*(.*)", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if match:
        cleaned = match.group(1)

    cleaned = cleaned.strip()
    # Only unwrap a genuinely matching pair of quotes around the whole query --
    # a plain trailing strip('"') would also eat the closing quote off a query
    # that legitimately ends in a quoted identifier, e.g. FROM "orders".
    if len(cleaned) >= 2 and cleaned.startswith('"') and cleaned.endswith('"'):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def execute_read_only_query(engine: Engine | None, sql_query, max_rows=None):
    """Execute in a PostgreSQL read-only transaction and return serialisable rows.

    This prevents writes even if a validator regression or prompt-injection
    bypass occurs. It is intentionally separate from SQLDatabase.run(), which
    does not give us control over the transaction mode.
    """
    engine = engine if engine is not None else get_engine()
    with engine.connect() as connection, connection.begin():
        connection.execute(text("SET TRANSACTION READ ONLY"))
        limit = max_rows or integer("RAG_QUERY_MAX_ROWS", 200)
        if limit <= 0:
            raise ValueError("RAG_QUERY_MAX_ROWS must be greater than zero")
        bounded_query = (
            f"SELECT * FROM ({sql_query.rstrip(';')}) AS rag_bounded_query LIMIT :rag_max_rows"
        )
        result = connection.execute(text(bounded_query), {"rag_max_rows": limit})
        return [dict(row._mapping) for row in result]


def generate_sql(llm, dialect, table_info, question):
    prompt = SQL_PROMPT.format(dialect=dialect, table_info=table_info, question=question)
    return clean_sql(llm.invoke(prompt).content)


def correct_sql(llm, dialect, table_info, question, sql_query, error):
    prompt = CORRECTION_PROMPT.format(
        dialect=dialect, table_info=table_info, question=question, sql_query=sql_query, error=error
    )
    return clean_sql(llm.invoke(prompt).content)


def ask(question, llm=None, db=None, engine=None, max_retries=2):
    """Generate SQL, then execute it, regenerating on execution failure.

    A join or aggregation the model got wrong on the first try (bad column,
    wrong table) usually fails loudly rather than silently -- feeding that
    error back gives the model a real second chance instead of giving up.
    See query_construction/retry.py for the shared guard/execute/correct loop.
    """
    llm = llm or get_llm()
    if db is None:
        engine = engine or get_engine()
        db = get_database(engine)
    dialect, table_info = db.dialect, db.get_table_info()

    return retry.run(
        question,
        generate=lambda q: generate_sql(llm, dialect, table_info, q),
        correct=lambda query, error: correct_sql(llm, dialect, table_info, question, query, error),
        guard=select_only_error,
        execute=lambda query: execute_read_only_query(engine, query),
        max_retries=max_retries,
        query_label="SQL",
    )


def main():
    parser = argparse.ArgumentParser(description="Text-to-SQL retrieval over toy business data")
    parser.add_argument("question", help="Natural language question")
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Correction attempts if the generated SQL fails to execute",
    )
    args = parser.parse_args()

    ask(args.question, max_retries=args.max_retries)


if __name__ == "__main__":
    main()
