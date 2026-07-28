"""Safety validation for LLM-generated SQL: the read-only-subset guard.

This is deliberately a defence-in-depth check, not the authority that makes
a query safe. PostgreSQL enforces the real boundary in
retrievers/sql.py's execute_read_only_query(), and READONLY_DATABASE_URL
must still use a least-privilege role that has SELECT access only to the
retriever's TABLES.
"""

import re

FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|MERGE|UPSERT|COPY|ALTER|CREATE|DROP|TRUNCATE|"
    r"GRANT|REVOKE|VACUUM|ANALYZE|CALL|DO|EXECUTE|LOCK|INTO|FOR\s+(?:UPDATE|SHARE|"
    r"NO\s+KEY\s+UPDATE|KEY\s+SHARE))\b",
    re.IGNORECASE,
)


def select_only_error(sql_query):
    """Return why *sql_query* is unsafe, or None for our read-query subset.

    The generated SQL does not need comments or multiple statements, so we
    reject them instead of trying to parse every PostgreSQL edge case. A
    SELECT/WITH prefix alone is insufficient because PostgreSQL permits
    data-modifying CTEs, e.g. ``WITH x AS (DELETE ... ) SELECT ...``.
    """
    statement = sql_query.strip()
    if statement.endswith(";"):
        statement = statement[:-1].rstrip()

    if not statement:
        return "query is empty"
    if ";" in statement:
        return "multiple statements are not allowed"
    if "--" in statement or "/*" in statement or "*/" in statement:
        return "SQL comments are not allowed"
    if not re.match(r"^(SELECT|WITH)\b", statement, flags=re.IGNORECASE):
        return "query must start with SELECT or WITH"
    if FORBIDDEN_SQL.search(statement):
        return "query contains a non-read-only SQL clause"

    return None


def is_select_only(sql_query):
    return select_only_error(sql_query) is None
