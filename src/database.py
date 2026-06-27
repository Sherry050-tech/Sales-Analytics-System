"""
database.py -- SQLite Database Module (Module 1).

Provides full CRUD operations for the Sales Analytics System.
Creates and manages the SQLite database, imports data from
Pandas DataFrames, and supports add/view/update/delete/search
operations on the orders table.
"""

import sqlite3
from contextlib import contextmanager
from typing import Any, Generator

import pandas as pd

from src.utils import DB_PATH, ensure_directories


class DatabaseManager:
    """
    Manages all SQLite database operations for the sales system.

    Uses context-managed connections to ensure proper resource cleanup,
    and parameterized queries to prevent SQL injection.
    """

    # SQL schema for the orders table
    _CREATE_TABLE_SQL = """
        CREATE TABLE IF NOT EXISTS orders (
            row_id          INTEGER PRIMARY KEY,
            order_id        TEXT NOT NULL,
            order_date      TEXT,
            ship_date       TEXT,
            ship_mode       TEXT,
            customer_id     TEXT,
            customer_name   TEXT,
            segment         TEXT,
            country         TEXT,
            city            TEXT,
            state           TEXT,
            postal_code     TEXT,
            region          TEXT,
            product_id      TEXT,
            category        TEXT,
            sub_category    TEXT,
            product_name    TEXT,
            sales           REAL DEFAULT 0,
            quantity         INTEGER DEFAULT 0,
            discount        REAL DEFAULT 0,
            profit          REAL DEFAULT 0
        );
    """

    def __init__(self, db_path: str = DB_PATH) -> None:
        """
        Initialize the DatabaseManager.

        Args:
            db_path: Path to the SQLite database file.
        """
        self._db_path = db_path
        ensure_directories()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        """Yield a database connection with automatic commit/rollback."""
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except sqlite3.Error:
            conn.rollback()
            raise
        finally:
            conn.close()

    # -- Table Management ----------------------------------------------------

    def create_tables(self) -> None:
        """Create the orders table if it doesn't exist."""
        with self._connect() as conn:
            conn.execute(self._CREATE_TABLE_SQL)
        print("  [OK] Database tables created")

    def import_from_dataframe(self, df: pd.DataFrame) -> int:
        """
        Bulk import data from a Pandas DataFrame into the orders table.

        Args:
            df: DataFrame with columns matching the orders table schema.

        Returns:
            Number of rows imported.
        """
        # Map DataFrame columns to database columns
        col_map = {
            "Row ID": "row_id", "Order ID": "order_id",
            "Order Date": "order_date", "Ship Date": "ship_date",
            "Ship Mode": "ship_mode", "Customer ID": "customer_id",
            "Customer Name": "customer_name", "Segment": "segment",
            "Country": "country", "City": "city", "State": "state",
            "Postal Code": "postal_code", "Region": "region",
            "Product ID": "product_id", "Category": "category",
            "Sub-Category": "sub_category", "Product Name": "product_name",
            "Sales": "sales", "Quantity": "quantity",
            "Discount": "discount", "Profit": "profit",
        }

        db_df = df.rename(columns=col_map)
        valid_cols = [v for v in col_map.values() if v in db_df.columns]
        db_df = db_df[valid_cols]

        # Convert datetime to string for SQLite
        for col in ["order_date", "ship_date"]:
            if col in db_df.columns:
                db_df[col] = db_df[col].astype(str)

        with self._connect() as conn:
            conn.execute("DELETE FROM orders")
            db_df.to_sql("orders", conn, if_exists="append", index=False)

        row_count = len(db_df)
        print(f"  [OK] Imported {row_count:,} rows into database")
        return row_count

    # -- CRUD Operations -----------------------------------------------------

    def add_order(self, order_data: dict[str, Any]) -> int:
        """
        Add a new order to the database.

        Args:
            order_data: Dictionary with column names as keys.

        Returns:
            The row_id of the newly inserted order.
        """
        columns = ", ".join(order_data.keys())
        placeholders = ", ".join("?" for _ in order_data)
        sql = f"INSERT INTO orders ({columns}) VALUES ({placeholders})"

        with self._connect() as conn:
            cursor = conn.execute(sql, list(order_data.values()))
            return cursor.lastrowid

    def view_orders(self, limit: int = 20, offset: int = 0) -> list[dict]:
        """
        Retrieve orders with pagination.

        Args:
            limit: Maximum number of rows to return.
            offset: Number of rows to skip.

        Returns:
            List of order dictionaries.
        """
        sql = "SELECT * FROM orders ORDER BY row_id LIMIT ? OFFSET ?"
        with self._connect() as conn:
            rows = conn.execute(sql, (limit, offset)).fetchall()
            return [dict(row) for row in rows]

    def get_order_by_id(self, row_id: int) -> dict | None:
        """Retrieve a single order by its row_id."""
        sql = "SELECT * FROM orders WHERE row_id = ?"
        with self._connect() as conn:
            row = conn.execute(sql, (row_id,)).fetchone()
            return dict(row) if row else None

    def update_order(self, row_id: int, updates: dict[str, Any]) -> bool:
        """
        Update an existing order.

        Args:
            row_id: The row_id of the order to update.
            updates: Dictionary of column-value pairs to update.

        Returns:
            True if the order was found and updated.
        """
        set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
        sql = f"UPDATE orders SET {set_clause} WHERE row_id = ?"
        values = list(updates.values()) + [row_id]

        with self._connect() as conn:
            cursor = conn.execute(sql, values)
            return cursor.rowcount > 0

    def delete_order(self, row_id: int) -> bool:
        """
        Delete an order by its row_id.

        Args:
            row_id: The row_id of the order to delete.

        Returns:
            True if the order was found and deleted.
        """
        sql = "DELETE FROM orders WHERE row_id = ?"
        with self._connect() as conn:
            cursor = conn.execute(sql, (row_id,))
            return cursor.rowcount > 0

    def search_orders(self, keyword: str, limit: int = 50) -> list[dict]:
        """
        Search orders across multiple text columns.

        Args:
            keyword: Search term to match against order fields.
            limit: Maximum results to return.

        Returns:
            List of matching order dictionaries.
        """
        sql = """
            SELECT * FROM orders
            WHERE order_id LIKE ?
               OR customer_name LIKE ?
               OR product_name LIKE ?
               OR category LIKE ?
               OR city LIKE ?
               OR state LIKE ?
               OR region LIKE ?
            ORDER BY row_id
            LIMIT ?
        """
        pattern = f"%{keyword}%"
        params = [pattern] * 7 + [limit]

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

    def count_orders(self) -> int:
        """Return total number of orders in the database."""
        with self._connect() as conn:
            result = conn.execute("SELECT COUNT(*) FROM orders").fetchone()
            return result[0]

    # -- SQL Analytics (Module 5) --------------------------------------------

    def execute_query(self, sql: str, params: tuple = ()) -> list[dict]:
        """
        Execute an arbitrary read-only SQL query.

        Args:
            sql: SQL SELECT statement.
            params: Query parameters.

        Returns:
            List of result dictionaries.
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

    def sql_top_customers(self, n: int = 10) -> list[dict]:
        """Top N customers by total sales."""
        return self.execute_query("""
            SELECT customer_name, customer_id,
                   ROUND(SUM(sales), 2) as total_sales,
                   COUNT(*) as total_orders
            FROM orders
            GROUP BY customer_id
            ORDER BY total_sales DESC
            LIMIT ?
        """, (n,))

    def sql_highest_selling_products(self, n: int = 10) -> list[dict]:
        """Top N products by total sales."""
        return self.execute_query("""
            SELECT product_name,
                   ROUND(SUM(sales), 2) as total_sales,
                   SUM(quantity) as total_quantity
            FROM orders
            GROUP BY product_name
            ORDER BY total_sales DESC
            LIMIT ?
        """, (n,))

    def sql_revenue_by_category(self) -> list[dict]:
        """Total revenue grouped by category."""
        return self.execute_query("""
            SELECT category,
                   ROUND(SUM(sales), 2) as revenue,
                   ROUND(SUM(profit), 2) as profit,
                   COUNT(*) as orders
            FROM orders
            GROUP BY category
            ORDER BY revenue DESC
        """)

    def sql_revenue_by_region(self) -> list[dict]:
        """Total revenue grouped by region."""
        return self.execute_query("""
            SELECT region,
                   ROUND(SUM(sales), 2) as revenue,
                   ROUND(SUM(profit), 2) as profit,
                   COUNT(*) as orders
            FROM orders
            GROUP BY region
            ORDER BY revenue DESC
        """)

    def sql_monthly_revenue(self) -> list[dict]:
        """Monthly revenue breakdown."""
        return self.execute_query("""
            SELECT SUBSTR(order_date, 1, 7) as month,
                   ROUND(SUM(sales), 2) as revenue,
                   ROUND(SUM(profit), 2) as profit
            FROM orders
            GROUP BY month
            ORDER BY month
        """)

    def sql_average_profit(self) -> list[dict]:
        """Average profit per order and per category."""
        return self.execute_query("""
            SELECT category,
                   ROUND(AVG(profit), 2) as avg_profit,
                   ROUND(AVG(sales), 2) as avg_sales
            FROM orders
            GROUP BY category
            ORDER BY avg_profit DESC
        """)

    def sql_most_profitable_city(self, n: int = 10) -> list[dict]:
        """Top N most profitable cities."""
        return self.execute_query("""
            SELECT city, state,
                   ROUND(SUM(profit), 2) as total_profit,
                   ROUND(SUM(sales), 2) as total_sales
            FROM orders
            GROUP BY city, state
            ORDER BY total_profit DESC
            LIMIT ?
        """, (n,))

    def sql_least_profitable_city(self, n: int = 10) -> list[dict]:
        """Bottom N least profitable cities."""
        return self.execute_query("""
            SELECT city, state,
                   ROUND(SUM(profit), 2) as total_profit,
                   ROUND(SUM(sales), 2) as total_sales
            FROM orders
            GROUP BY city, state
            ORDER BY total_profit ASC
            LIMIT ?
        """, (n,))
