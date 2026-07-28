"""Safety-regression tests for LLM-generated SQL and Cypher."""

import unittest

from query_construction.guards.cypher import is_read_only, read_only_error
from query_construction.guards.sql import is_select_only, select_only_error


class SqlSafetyTests(unittest.TestCase):
    def test_allows_select_and_read_only_cte(self):
        self.assertTrue(is_select_only("SELECT count(*) FROM orders;"))
        self.assertTrue(
            is_select_only(
                "WITH monthly_orders AS (SELECT * FROM orders) SELECT count(*) FROM monthly_orders"
            )
        )

    def test_allows_multi_table_join_with_group_by_and_having(self):
        self.assertTrue(
            is_select_only(
                "SELECT c.name, COUNT(*) AS order_count "
                "FROM customers c "
                "JOIN orders o ON c.customer_id = o.customer_id "
                "JOIN products p ON o.product_id = p.product_id "
                "WHERE p.category = 'Widgets' "
                "GROUP BY c.name, c.customer_id "
                "HAVING COUNT(*) > 3"
            )
        )

    def test_rejects_stacked_and_data_modifying_queries(self):
        for query in (
            "SELECT 1; DELETE FROM orders",
            "WITH deleted AS (DELETE FROM orders RETURNING *) SELECT * FROM deleted",
            "SELECT * INTO archived_orders FROM orders",
            "UPDATE orders SET quantity = 0",
        ):
            with self.subTest(query=query):
                self.assertFalse(is_select_only(query), select_only_error(query))


class CypherSafetyTests(unittest.TestCase):
    def test_allows_movie_graph_read_queries(self):
        self.assertTrue(
            is_read_only(
                "MATCH (p:Person {name: 'Tom Hanks'})-[:ACTED_IN]->(m:Movie) RETURN m.title"
            )
        )
        self.assertTrue(
            is_read_only("OPTIONAL MATCH (p:Person)-[:DIRECTED]->(m:Movie) RETURN p.name, m.title")
        )

    def test_rejects_writes_procedures_and_multiple_statements(self):
        for query in (
            "MATCH (n) SET n.flag = true RETURN n",
            "CALL dbms.procedures() YIELD name RETURN name",
            "MATCH (n) RETURN n; MATCH (m) RETURN m",
            "SHOW DATABASES",
        ):
            with self.subTest(query=query):
                self.assertFalse(is_read_only(query), read_only_error(query))

    def test_allows_start_and_stop_as_ordinary_property_names(self):
        # "start"/"stop" are plausible property names (e.g. event timestamps).
        # A bare substring match against the legacy START clause keyword must
        # not refuse a read-only query that merely references such a property.
        for query in (
            "MATCH (e:Event) WHERE e.start > 100 RETURN e",
            "MATCH (e:Event) RETURN e.stop",
        ):
            with self.subTest(query=query):
                self.assertTrue(is_read_only(query), read_only_error(query))


if __name__ == "__main__":
    unittest.main()
