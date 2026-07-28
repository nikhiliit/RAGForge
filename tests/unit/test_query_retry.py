"""Unit tests for the shared generate -> guard -> execute retry loop.

Exercises query_construction/retry.py directly with plain stub callables,
independent of any SQL/Cypher specifics (those are covered indirectly by
tests/test_query_construction.py).
"""

import unittest

from query_construction import retry


class RetryRunTests(unittest.TestCase):
    def test_regenerates_once_and_succeeds_on_second_attempt(self):
        generate_calls, correct_calls, execute_calls = [], [], []

        def generate(question):
            generate_calls.append(question)
            return "bad-query"

        def correct(query, error):
            correct_calls.append((query, error))
            return "good-query"

        def execute(query):
            execute_calls.append(query)
            if query == "bad-query":
                raise ValueError("boom")
            return "result"

        outcome = retry.run("q", generate, correct, guard=lambda q: None, execute=execute)

        self.assertEqual(outcome.query, "good-query")
        self.assertEqual(outcome.value, "result")
        self.assertEqual(outcome.attempts, 2)
        self.assertEqual(generate_calls, ["q"])
        self.assertEqual(correct_calls, [("bad-query", "boom")])
        self.assertEqual(execute_calls, ["bad-query", "good-query"])

    def test_reraises_after_exhausting_retries(self):
        def execute(query):
            raise ValueError("always fails")

        with self.assertRaises(ValueError):
            retry.run(
                "q",
                generate=lambda q: "query",
                correct=lambda query, error: "query",
                guard=lambda q: None,
                execute=execute,
                max_retries=2,
            )

    def test_never_executes_a_query_that_fails_the_guard(self):
        execute_calls = []

        def execute(query):
            execute_calls.append(query)
            return "result"

        def guard(query):
            return None if query == "safe" else "not allowed"

        outcome = retry.run(
            "q",
            generate=lambda q: "unsafe",
            correct=lambda query, error: "safe",
            guard=guard,
            execute=execute,
        )

        self.assertEqual(outcome.query, "unsafe")
        self.assertIsNone(outcome.value)
        self.assertEqual(outcome.refusal_reason, "not allowed")
        self.assertTrue(outcome.refused)
        self.assertEqual(outcome.attempts, 1)
        self.assertEqual(execute_calls, [])

    def test_negative_max_retries_raises_a_clear_error(self):
        # range(max_retries + 1) is empty for a negative value, which would
        # otherwise fall through the loop to the "unreachable" assertion
        # instead of failing with a message that points at the actual cause.
        with self.assertRaises(ValueError):
            retry.run(
                "q",
                generate=lambda q: "query",
                correct=lambda query, error: "query",
                guard=lambda q: None,
                execute=lambda q: "result",
                max_retries=-1,
            )

    def test_guard_also_blocks_a_corrected_query(self):
        execute_calls = []

        def execute(query):
            execute_calls.append(query)
            raise ValueError("boom")

        def guard(query):
            return None if query == "first" else "not allowed"

        outcome = retry.run(
            "q",
            generate=lambda q: "first",
            correct=lambda query, error: "second",
            guard=guard,
            execute=execute,
        )

        self.assertEqual(outcome.query, "second")
        self.assertIsNone(outcome.value)
        self.assertEqual(outcome.refusal_reason, "not allowed")
        self.assertTrue(outcome.refused)
        self.assertEqual(outcome.attempts, 2)
        self.assertEqual(execute_calls, ["first"])


if __name__ == "__main__":
    unittest.main()
