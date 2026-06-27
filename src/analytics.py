"""
analytics.py -- Exploratory Data Analysis & NumPy Statistics (Modules 3-4).

Performs comprehensive EDA on the Superstore dataset: revenue/profit
summaries, product rankings, category/region breakdowns, customer
analytics, and advanced NumPy statistical calculations.
"""

from typing import Any

import numpy as np
import pandas as pd

from src.utils import currency, percentage, header, sub_header, print_table


class SalesAnalytics:
    """
    Performs exploratory data analysis and statistical computations
    on the cleaned Superstore dataset.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        """
        Initialize with a cleaned DataFrame.

        Args:
            df: Cleaned Superstore DataFrame with all expected columns.
        """
        self._df = df.copy()
        if "Order Date" in self._df.columns:
            self._df["Order Date"] = pd.to_datetime(
                self._df["Order Date"], errors="coerce"
            )

    # ========================================================================
    #  Module 3 -- Exploratory Data Analysis
    # ========================================================================

    def total_revenue(self) -> float:
        """Calculate total revenue (sum of Sales)."""
        return float(self._df["Sales"].sum())

    def total_profit(self) -> float:
        """Calculate total profit."""
        return float(self._df["Profit"].sum())

    def total_orders(self) -> int:
        """Count unique orders."""
        return int(self._df["Order ID"].nunique())

    def avg_order_value(self) -> float:
        """Calculate average order value (total sales / unique orders)."""
        orders = self.total_orders()
        return self.total_revenue() / orders if orders > 0 else 0.0

    def monthly_sales(self) -> pd.DataFrame:
        """Monthly sales aggregation."""
        df = self._df.copy()
        df["YearMonth"] = df["Order Date"].dt.to_period("M")
        result = (
            df.groupby("YearMonth")["Sales"]
            .sum()
            .reset_index()
            .rename(columns={"Sales": "Total Sales"})
        )
        result["YearMonth"] = result["YearMonth"].astype(str)
        return result

    def monthly_profit(self) -> pd.DataFrame:
        """Monthly profit aggregation."""
        df = self._df.copy()
        df["YearMonth"] = df["Order Date"].dt.to_period("M")
        result = (
            df.groupby("YearMonth")["Profit"]
            .sum()
            .reset_index()
            .rename(columns={"Profit": "Total Profit"})
        )
        result["YearMonth"] = result["YearMonth"].astype(str)
        return result

    def top_products(self, n: int = 10) -> pd.DataFrame:
        """Top N products by sales."""
        return (
            self._df.groupby("Product Name")["Sales"]
            .sum()
            .nlargest(n)
            .reset_index()
            .rename(columns={"Sales": "Total Sales"})
        )

    def bottom_products(self, n: int = 10) -> pd.DataFrame:
        """Bottom N products by sales."""
        return (
            self._df.groupby("Product Name")["Sales"]
            .sum()
            .nsmallest(n)
            .reset_index()
            .rename(columns={"Sales": "Total Sales"})
        )

    def best_category(self) -> pd.Series:
        """Category with highest total sales."""
        cat_sales = self._df.groupby("Category")["Sales"].sum()
        best = cat_sales.idxmax()
        return pd.Series({"Category": best, "Sales": cat_sales[best]})

    def worst_category(self) -> pd.Series:
        """Category with lowest total sales."""
        cat_sales = self._df.groupby("Category")["Sales"].sum()
        worst = cat_sales.idxmin()
        return pd.Series({"Category": worst, "Sales": cat_sales[worst]})

    def region_sales(self) -> pd.DataFrame:
        """Sales and profit breakdown by region."""
        return (
            self._df.groupby("Region")
            .agg({"Sales": "sum", "Profit": "sum", "Order ID": "nunique"})
            .rename(columns={"Order ID": "Orders"})
            .sort_values("Sales", ascending=False)
            .reset_index()
        )

    def state_sales(self) -> pd.DataFrame:
        """Sales and profit breakdown by state."""
        return (
            self._df.groupby("State")
            .agg({"Sales": "sum", "Profit": "sum"})
            .sort_values("Sales", ascending=False)
            .reset_index()
        )

    def customer_rankings(self, n: int = 10) -> pd.DataFrame:
        """Top N customers by total sales."""
        return (
            self._df.groupby(["Customer ID", "Customer Name"])
            .agg({"Sales": "sum", "Profit": "sum", "Order ID": "nunique"})
            .rename(columns={"Order ID": "Orders"})
            .sort_values("Sales", ascending=False)
            .head(n)
            .reset_index()
        )

    def avg_discount(self) -> float:
        """Calculate average discount across all orders."""
        return float(self._df["Discount"].mean())

    def profit_margin(self) -> float:
        """Calculate overall profit margin (Profit / Sales x 100)."""
        total_sales = self.total_revenue()
        if total_sales == 0:
            return 0.0
        return (self.total_profit() / total_sales) * 100

    # ========================================================================
    #  Module 4 -- NumPy Statistics
    # ========================================================================

    def calculate_statistics(self) -> dict[str, dict[str, Any]]:
        """
        Compute comprehensive NumPy statistics for Sales and Profit.

        Returns:
            Nested dict with 'Sales' and 'Profit' statistics including
            mean, median, mode, std, variance, percentiles, and correlation.
        """
        sales = self._df["Sales"].to_numpy()
        profit = self._df["Profit"].to_numpy()

        def _stats(arr: np.ndarray) -> dict[str, float]:
            """Compute stats for a single array."""
            rounded = np.round(arr, 2)
            values, counts = np.unique(rounded, return_counts=True)
            mode_val = float(values[np.argmax(counts)])

            return {
                "Mean": float(np.mean(arr)),
                "Median": float(np.median(arr)),
                "Mode": mode_val,
                "Std Dev": float(np.std(arr, ddof=1)),
                "Variance": float(np.var(arr, ddof=1)),
                "25th Percentile": float(np.percentile(arr, 25)),
                "50th Percentile": float(np.percentile(arr, 50)),
                "75th Percentile": float(np.percentile(arr, 75)),
                "90th Percentile": float(np.percentile(arr, 90)),
                "Min": float(np.min(arr)),
                "Max": float(np.max(arr)),
            }

        correlation = float(np.corrcoef(sales, profit)[0, 1])

        return {
            "Sales": _stats(sales),
            "Profit": _stats(profit),
            "Correlation (Sales-Profit)": correlation,
        }

    # ========================================================================
    #  Display Methods -- Pretty-print to console
    # ========================================================================

    def display_summary(self) -> None:
        """Display the full EDA summary to console."""
        print(header("EXPLORATORY DATA ANALYSIS"))

        print(sub_header("Key Metrics"))
        print(f"  Total Revenue:       {currency(self.total_revenue())}")
        print(f"  Total Profit:        {currency(self.total_profit())}")
        print(f"  Total Orders:        {self.total_orders():,}")
        print(f"  Avg Order Value:     {currency(self.avg_order_value())}")
        print(f"  Average Discount:    {percentage(self.avg_discount() * 100)}")
        print(f"  Profit Margin:       {percentage(self.profit_margin())}")

        best = self.best_category()
        worst = self.worst_category()
        print(sub_header("Category Performance"))
        print(f"  Best Category:   {best['Category']}  ({currency(best['Sales'])})")
        print(f"  Worst Category:  {worst['Category']}  ({currency(worst['Sales'])})")

        print(sub_header("Region-wise Sales"))
        region = self.region_sales()
        print_table(
            ["Region", "Sales", "Profit", "Orders"],
            [
                [r["Region"], currency(r["Sales"]), currency(r["Profit"]), r["Orders"]]
                for _, r in region.iterrows()
            ],
        )

        print(sub_header("Top 10 Products by Sales"))
        top = self.top_products(10)
        print_table(
            ["Product Name", "Total Sales"],
            [[r["Product Name"], currency(r["Total Sales"])]
             for _, r in top.iterrows()],
        )

        print(sub_header("Bottom 10 Products by Sales"))
        bottom = self.bottom_products(10)
        print_table(
            ["Product Name", "Total Sales"],
            [[r["Product Name"], currency(r["Total Sales"])]
             for _, r in bottom.iterrows()],
        )

        print(sub_header("Top 10 Customers"))
        customers = self.customer_rankings(10)
        print_table(
            ["Customer Name", "Sales", "Profit", "Orders"],
            [
                [r["Customer Name"], currency(r["Sales"]),
                 currency(r["Profit"]), r["Orders"]]
                for _, r in customers.iterrows()
            ],
        )

        print(sub_header("Monthly Sales (Latest 12)"))
        monthly = self.monthly_sales().tail(12)
        print_table(
            ["Month", "Total Sales"],
            [[r["YearMonth"], currency(r["Total Sales"])]
             for _, r in monthly.iterrows()],
        )

    def display_statistics(self) -> None:
        """Display NumPy statistics to console."""
        print(header("NUMPY STATISTICAL ANALYSIS"))
        stats = self.calculate_statistics()

        for col in ["Sales", "Profit"]:
            print(sub_header(f"{col} Statistics"))
            for metric, value in stats[col].items():
                print(f"  {metric:<20s} {currency(value)}")

        corr = stats["Correlation (Sales-Profit)"]
        print(sub_header("Correlation Analysis"))
        print(f"  Sales <-> Profit Correlation:  {corr:.4f}")
        if corr > 0.7:
            print("  -> Strong positive correlation")
        elif corr > 0.4:
            print("  -> Moderate positive correlation")
        elif corr > 0:
            print("  -> Weak positive correlation")
        else:
            print("  -> Negative or no correlation")

    def display_state_sales(self) -> None:
        """Display top states by sales."""
        print(sub_header("Top 15 States by Sales"))
        states = self.state_sales().head(15)
        print_table(
            ["State", "Sales", "Profit"],
            [
                [r["State"], currency(r["Sales"]), currency(r["Profit"])]
                for _, r in states.iterrows()
            ],
        )
