"""Text-to-Cypher retrieval over the toy movie graph.

We build this as our own thin generate -> guard -> execute flow instead of
using LangChain's GraphCypherQAChain, because that chain generates and
executes Cypher in one step with no interception point in between (it
requires allow_dangerous_requests=True precisely because of this). Doing
it ourselves lets us refuse any write clause before it ever reaches Neo4j
— the same read-only guarantee we get from the rag_readonly Postgres role,
since Aura Free has no custom-role support to enforce it at the DB level.

Prompt templates live in prompts/cypher.py and the safety guard lives in
guards/cypher.py, both as data/validation separate from this orchestration —
this file just wires them together with generate -> guard -> execute
retried through retry.py, and exposes the CLI.

Usage:
    python -m query_construction.retrievers.graph "Which movies did Tom Hanks act in?"
"""

import argparse
import os
import re

from langchain_neo4j import Neo4jGraph

from models.llm import get_llm
from query_construction import retry
from query_construction.guards.cypher import read_only_error
from query_construction.prompts.cypher import CORRECTION_PROMPT, CYPHER_PROMPT
from settings import load_environment, required


def get_graph():
    load_environment()
    return Neo4jGraph(
        url=required("NEO4J_URI"),
        username=required("NEO4J_USERNAME"),
        password=required("NEO4J_PASSWORD"),
        database=required("NEO4J_DATABASE"),
    )


def clean_cypher(cypher_text):
    cleaned = cypher_text.strip()
    cleaned = re.sub(r"^```(cypher)?\s*|```$", "", cleaned, flags=re.IGNORECASE | re.MULTILINE)
    return cleaned.strip()


def generate_cypher(llm, schema, question):
    prompt = CYPHER_PROMPT.format(schema=schema, question=question)
    return clean_cypher(llm.invoke(prompt).content)


def correct_cypher(llm, schema, question, cypher_query, error):
    prompt = CORRECTION_PROMPT.format(
        schema=schema, question=question, cypher_query=cypher_query, error=error
    )
    return clean_cypher(llm.invoke(prompt).content)


def ask(question, llm=None, graph=None, max_retries=2):
    """Generate Cypher, then execute it, regenerating on execution failure.

    A multi-hop query the model got wrong on the first try (bad relationship
    direction, unknown property) fails loudly against the graph rather than
    silently -- feeding that error back gives the model a real second chance.
    See query_construction/retry.py for the shared guard/execute/correct loop.
    """
    llm = llm or get_llm()
    graph = graph or get_graph()
    graph.refresh_schema()
    schema = graph.schema

    max_rows = int(os.getenv("RAG_QUERY_MAX_ROWS", "200"))
    if max_rows <= 0:
        raise ValueError("RAG_QUERY_MAX_ROWS must be greater than zero")

    def execute_bounded(query):
        bounded = re.sub(
            r"\bLIMIT\s+\d+\s*$",
            f"LIMIT {max_rows}",
            query,
            flags=re.IGNORECASE,
        )
        if not re.search(r"\bLIMIT\s+\d+\s*$", bounded, flags=re.IGNORECASE):
            bounded = f"{bounded.rstrip(';')} LIMIT {max_rows}"
        return graph.query(bounded)

    return retry.run(
        question,
        generate=lambda q: generate_cypher(llm, schema, q),
        correct=lambda query, error: correct_cypher(llm, schema, question, query, error),
        guard=read_only_error,
        execute=execute_bounded,
        max_retries=max_retries,
        query_label="Cypher",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Text-to-Cypher retrieval over the toy movie graph"
    )
    parser.add_argument("question", help="Natural language question")
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Correction attempts if the generated Cypher fails to execute",
    )
    args = parser.parse_args()

    ask(args.question, max_retries=args.max_retries)


if __name__ == "__main__":
    main()
