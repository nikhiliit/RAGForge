"""Create and seed toy relational tables (customers, orders) used by the
text-to-SQL retrieval branch. Safe to re-run — truncates and reseeds.

Usage:
    python -m query_construction.setup.sql
"""

import logging
import os
import random
from datetime import date, timedelta

import psycopg

from settings import load_environment

load_environment()
logger = logging.getLogger(__name__)

CUSTOMERS = [
    (1, "Alice Chen", "APAC"),
    (2, "Ben Carter", "EMEA"),
    (3, "Priya Nair", "APAC"),
    (4, "Diego Alvarez", "LATAM"),
    (5, "Fatima Ahmed", "EMEA"),
]

# (product_id, name, category, unit_price). A separate table (rather than a
# free-text orders.product column) is what lets the retriever's few-shot
# examples exercise a real join + category aggregation.
PRODUCTS = [
    (1, "Widget A", "Widgets", 24.99),
    (2, "Widget B", "Widgets", 34.99),
    (3, "Gadget X", "Gadgets", 59.99),
    (4, "Gadget Y", "Gadgets", 79.99),
    (5, "Gizmo Z", "Gizmos", 14.99),
]


def create_schema(cur):
    # DROP + CREATE rather than CREATE IF NOT EXISTS: this schema is owned
    # entirely by this script, so a rerun should always match its current
    # column definitions -- CREATE IF NOT EXISTS silently keeps a stale
    # column set (e.g. orders.product instead of orders.product_id) around
    # on a table that already exists from a previous version of this script.
    cur.execute("DROP TABLE IF EXISTS orders, products, customers CASCADE")
    cur.execute("""
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            region TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            unit_price NUMERIC(10, 2) NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE orders (
            order_id SERIAL PRIMARY KEY,
            customer_id INTEGER REFERENCES customers(customer_id),
            product_id INTEGER REFERENCES products(product_id),
            quantity INTEGER NOT NULL,
            amount NUMERIC(10, 2) NOT NULL,
            order_date DATE NOT NULL
        )
    """)


def seed_data(cur, num_orders=40):
    cur.execute("TRUNCATE orders, products, customers RESTART IDENTITY CASCADE")

    cur.executemany(
        "INSERT INTO customers (customer_id, name, region) VALUES (%s, %s, %s)",
        CUSTOMERS,
    )
    cur.executemany(
        "INSERT INTO products (product_id, name, category, unit_price) VALUES (%s, %s, %s, %s)",
        PRODUCTS,
    )

    random.seed(42)
    start = date(2026, 1, 1)
    rows = []
    for _ in range(num_orders):
        customer_id = random.choice(CUSTOMERS)[0]
        product_id, _, _, unit_price = random.choice(PRODUCTS)
        quantity = random.randint(1, 10)
        amount = round(quantity * float(unit_price), 2)
        order_date = start + timedelta(days=random.randint(0, 200))
        rows.append((customer_id, product_id, quantity, amount, order_date))

    cur.executemany(
        "INSERT INTO orders (customer_id, product_id, quantity, amount, order_date) "
        "VALUES (%s, %s, %s, %s, %s)",
        rows,
    )


def main():
    connection = os.environ["DATABASE_URL"]
    with psycopg.connect(connection, autocommit=True) as conn:
        with conn.cursor() as cur:
            create_schema(cur)
            seed_data(cur)
    logger.info("Seeded customers, products, and orders")


if __name__ == "__main__":
    main()
