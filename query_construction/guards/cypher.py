"""Safety validation for LLM-generated Cypher: the read-only-subset guard.

Aura Free cannot provide a separate read-only database role. We therefore
accept only the Cypher shape the movie retriever needs: a single MATCH (or
OPTIONAL MATCH) query that returns data. Procedures are rejected entirely
because a procedure call can have side effects even when the query text
contains no CREATE/SET/DELETE clause.
"""

import re

FORBIDDEN_CYPHER = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|CALL|FOREACH|LOAD\s+CSV|"
    r"ALTER|RENAME|GRANT|DENY|REVOKE|TERMINATE|USE)\b",
    re.IGNORECASE,
)


def read_only_error(cypher_query):
    """Return why *cypher_query* is unsafe, or None for our read-query subset."""
    statement = cypher_query.strip()
    if statement.endswith(";"):
        statement = statement[:-1].rstrip()

    if not statement:
        return "query is empty"
    if ";" in statement:
        return "multiple statements are not allowed"
    if "//" in statement or "/*" in statement or "*/" in statement:
        return "Cypher comments are not allowed"
    if not re.match(r"^(OPTIONAL\s+MATCH|MATCH)\b", statement, flags=re.IGNORECASE):
        return "query must start with MATCH or OPTIONAL MATCH"
    if not re.search(r"\bRETURN\b", statement, flags=re.IGNORECASE):
        return "query must include RETURN"
    if FORBIDDEN_CYPHER.search(statement):
        return "query contains a write, administrative, or procedure clause"

    return None


def is_read_only(cypher_query):
    return read_only_error(cypher_query) is None
