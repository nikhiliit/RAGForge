"""Unit tests for the hardened SQL/Cypher retry loops and vector search modes.

Pure unit tests: llm/db/graph/vectorstore are stubbed, no network calls and
no live Postgres/Neo4j connection.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from neo4j.exceptions import CypherSyntaxError

import query_construction.retrievers.graph as graph_retriever
import query_construction.retrievers.sql as sql_retriever
import query_construction.retrievers.vector as vector_query


class QueuedLLM:
    """Returns each queued response's .content in order, one per .invoke() call."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(content=self._responses.pop(0))


class FakeDB:
    dialect = "postgresql"

    def get_table_info(self):
        return "CREATE TABLE orders (order_id INTEGER, customer_id INTEGER);"


class FakeGraph:
    schema = "Node labels: Person, Movie. Relationships: ACTED_IN, DIRECTED."

    def refresh_schema(self):
        pass


class CleanSqlTests(unittest.TestCase):
    def test_unwraps_a_query_fully_wrapped_in_quotes(self):
        self.assertEqual(
            sql_retriever.clean_sql('"SELECT * FROM orders"'),
            "SELECT * FROM orders",
        )

    def test_preserves_a_trailing_quoted_identifier(self):
        # A bare strip('"') would eat the closing quote off a query that
        # legitimately ends in a quoted identifier, corrupting valid SQL.
        query = 'SELECT * FROM "orders"'
        self.assertEqual(sql_retriever.clean_sql(query), query)


class SqlRetryTests(unittest.TestCase):
    def test_regenerates_once_and_succeeds_on_second_attempt(self):
        llm = QueuedLLM(["SELECT * FROM ordrs", "SELECT * FROM orders"])
        with patch.object(
            sql_retriever,
            "execute_read_only_query",
            side_effect=[Exception('relation "ordrs" does not exist'), [{"n": 1}]],
        ) as execute:
            result = sql_retriever.ask("How many orders?", llm=llm, db=FakeDB())

        self.assertEqual(result.query, "SELECT * FROM orders")
        self.assertEqual(result.value, [{"n": 1}])
        self.assertEqual(execute.call_count, 2)

    def test_reraises_after_exhausting_retries(self):
        llm = QueuedLLM(["SELECT * FROM ordrs", "SELECT * FROM ordrs", "SELECT * FROM ordrs"])
        with (
            patch.object(
                sql_retriever,
                "execute_read_only_query",
                side_effect=RuntimeError('relation "ordrs" does not exist'),
            ),
            self.assertRaises(RuntimeError),
        ):
            sql_retriever.ask("How many orders?", llm=llm, db=FakeDB(), max_retries=2)

    def test_never_executes_a_corrected_query_that_fails_the_safety_guard(self):
        llm = QueuedLLM(["SELECT * FROM ordrs", "DELETE FROM orders"])
        with patch.object(
            sql_retriever,
            "execute_read_only_query",
            side_effect=Exception('relation "ordrs" does not exist'),
        ) as execute:
            result = sql_retriever.ask("How many orders?", llm=llm, db=FakeDB())

        self.assertEqual(result.query, "DELETE FROM orders")
        self.assertTrue(result.refused)
        self.assertIsNone(result.value)
        execute.assert_called_once()


class CypherRetryTests(unittest.TestCase):
    def test_regenerates_once_and_succeeds_on_second_attempt(self):
        llm = QueuedLLM(
            [
                "MATCH (p:Person {name: 'Tom Hanks'})-[:ACTS_IN]->(m) RETURN m",
                "MATCH (p:Person {name: 'Tom Hanks'})-[:ACTED_IN]->(m) RETURN m",
            ]
        )
        graph = FakeGraph()
        graph.query = unittest.mock.Mock(
            side_effect=[CypherSyntaxError("Unknown relationship type"), [{"m": "Forrest Gump"}]]
        )

        result = graph_retriever.ask("What did Tom Hanks act in?", llm=llm, graph=graph)

        self.assertEqual(
            result.query, "MATCH (p:Person {name: 'Tom Hanks'})-[:ACTED_IN]->(m) RETURN m"
        )
        self.assertEqual(result.value, [{"m": "Forrest Gump"}])
        self.assertEqual(graph.query.call_count, 2)

    def test_reraises_after_exhausting_retries(self):
        llm = QueuedLLM(["MATCH (n) RETURN n"] * 3)
        graph = FakeGraph()
        graph.query = unittest.mock.Mock(side_effect=CypherSyntaxError("boom"))

        with self.assertRaises(CypherSyntaxError):
            graph_retriever.ask("bad question", llm=llm, graph=graph, max_retries=2)

    def test_never_executes_a_corrected_query_that_fails_the_safety_guard(self):
        llm = QueuedLLM(["MATCH (n) RETURN n", "MATCH (n) SET n.flag = true RETURN n"])
        graph = FakeGraph()
        graph.query = unittest.mock.Mock(side_effect=CypherSyntaxError("boom"))

        result = graph_retriever.ask("bad question", llm=llm, graph=graph)

        self.assertEqual(result.query, "MATCH (n) SET n.flag = true RETURN n")
        self.assertTrue(result.refused)
        self.assertIsNone(result.value)
        graph.query.assert_called_once()


class FakeVectorStore:
    def __init__(self):
        self.calls = []

    def similarity_search_by_vector(self, vector, k):
        self.calls.append(("similarity", k))
        return ["doc-a", "doc-b"]

    def similarity_search_with_score_by_vector(self, vector, k):
        self.calls.append(("scored", k))
        return [("doc-a", 0.1), ("doc-b", 0.9)]

    def max_marginal_relevance_search_by_vector(self, vector, k, fetch_k):
        self.calls.append(("mmr", k, fetch_k))
        return ["doc-a", "doc-c"]


class FakeEmbeddingModel:
    def embed_query(self, text):
        return [0.0, 0.1, 0.2]


class VectorQueryTests(unittest.TestCase):
    def test_default_search_type_uses_plain_similarity_search(self):
        store = FakeVectorStore()
        _, documents = vector_query.ask(
            "q", embedding_model=FakeEmbeddingModel(), vectorstore=store, k=2
        )

        self.assertEqual(documents, ["doc-a", "doc-b"])
        self.assertEqual(store.calls, [("similarity", 2)])

    def test_mmr_search_type_calls_mmr_with_fetch_k(self):
        store = FakeVectorStore()
        _, documents = vector_query.ask(
            "q",
            embedding_model=FakeEmbeddingModel(),
            vectorstore=store,
            k=2,
            search_type="mmr",
            fetch_k=10,
        )

        self.assertEqual(documents, ["doc-a", "doc-c"])
        self.assertEqual(store.calls, [("mmr", 2, 10)])

    def test_score_threshold_drops_weak_matches(self):
        store = FakeVectorStore()
        _, documents = vector_query.ask(
            "q", embedding_model=FakeEmbeddingModel(), vectorstore=store, k=2, score_threshold=0.5
        )

        self.assertEqual(documents, ["doc-a"])
        self.assertEqual(store.calls, [("scored", 2)])


if __name__ == "__main__":
    unittest.main()
