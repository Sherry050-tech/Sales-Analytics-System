"""
visualization.py -- Data Visualization Module (Module 6).

Generates professional-quality sales charts using Matplotlib only
(no Seaborn). All charts are saved as high-DPI PNGs to the charts/
directory with a consistent, modern visual style.
"""

import os

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving charts
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from src.utils import CHARTS_DIR, ensure_directories


class SalesVisualizer:
    """
    Creates publication-quality sales visualizations using Matplotlib.

    Uses a cohesive color palette, professional styling, and consistent
    formatting across all chart types.
    """

    # Modern color palette
    _COLORS = {
        "primary": "#2563EB",
        "secondary": "#7C3AED",
        "accent": "#059669",
        "warning": "#D97706",
        "danger": "#DC2626",
        "info": "#0891B2",
    }

    _PALETTE = [
        "#2563EB", "#7C3AED", "#059669", "#D97706",
        "#DC2626", "#0891B2", "#DB2777", "#4F46E5",
        "#0D9488", "#EA580C", "#9333EA", "#16A34A",
    ]

    _PIE_COLORS = ["#2563EB", "#7C3AED", "#059669", "#D97706", "#DC2626"]

    def __init__(self, df: pd.DataFrame) -> None:
        """
        Initialize the visualizer.

        Args:
            df: Cleaned DataFrame with all expected columns.
        """
        self._df = df.copy()
        if "Order Date" in self._df.columns:
            self._df["Order Date"] = pd.to_datetime(
                self._df["Order Date"], errors="coerce"
            )
        ensure_directories()
        self._apply_global_style()

    def _apply_global_style(self) -> None:
        """Apply a consistent visual style to all Matplotlib plots."""
        plt.rcParams.update({
            "figure.facecolor": "#FAFBFC",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#D1D5DB",
            "axes.labelcolor": "#374151",
            "axes.titleweight": "bold",
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.alpha": 0.7,
            "grid.linestyle": "--",
            "xtick.color": "#6B7280",
            "ytick.color": "#6B7280",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Arial", "Helvetica"],
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.3,
        })

    def _save_chart(self, fig: plt.Figure, filename: str) -> str:
        """Save a chart to the charts directory and close it."""
        path = os.path.join(CHARTS_DIR, filename)
        fig.savefig(path)
        plt.close(fig)
        return path

    def _format_currency_axis(self, ax: plt.Axes, axis: str = "y") -> None:
        """Format axis ticks as currency."""
        formatter = mticker.FuncFormatter(lambda x, _: f"${x:,.0f}")
        if axis == "y":
            ax.yaxis.set_major_formatter(formatter)
        else:
            ax.xaxis.set_major_formatter(formatter)

    # ========================================================================
    #  Chart Generation Methods
    # ========================================================================

    def monthly_sales_line(self) -> str:
        """Generate a monthly sales trend line chart."""
        df = self._df.copy()
        df["YearMonth"] = df["Order Date"].dt.to_period("M")
        monthly = df.groupby("YearMonth")["Sales"].sum().reset_index()
        monthly["YearMonth"] = monthly["YearMonth"].astype(str)

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(
            range(len(monthly)), monthly["Sales"],
            color=self._COLORS["primary"], linewidth=2.5,
            marker="o", markersize=4, markerfacecolor="white",
            markeredgewidth=1.5, markeredgecolor=self._COLORS["primary"],
        )
        ax.fill_between(
            range(len(monthly)), monthly["Sales"],
            alpha=0.08, color=self._COLORS["primary"],
        )

        tick_positions = range(0, len(monthly), 3)
        ax.set_xticks(list(tick_positions))
        ax.set_xticklabels(
            [monthly["YearMonth"].iloc[i] for i in tick_positions],
            rotation=45, ha="right",
        )

        ax.set_title("Monthly Sales Trend", pad=15)
        ax.set_xlabel("Month")
        ax.set_ylabel("Sales ($)")
        self._format_currency_axis(ax)
        fig.tight_layout()
        path = self._save_chart(fig, "monthly_sales_line.png")
        print(f"    [OK] Monthly Sales Line -> {path}")
        return path

    def monthly_profit_line(self) -> str:
        """Generate a monthly profit trend line chart."""
        df = self._df.copy()
        df["YearMonth"] = df["Order Date"].dt.to_period("M")
        monthly = df.groupby("YearMonth")["Profit"].sum().reset_index()
        monthly["YearMonth"] = monthly["YearMonth"].astype(str)

        fig, ax = plt.subplots(figsize=(14, 6))

        profits = monthly["Profit"].values
        ax.plot(
            range(len(monthly)), profits,
            color=self._COLORS["accent"], linewidth=2.5,
            marker="o", markersize=4, markerfacecolor="white",
            markeredgewidth=1.5, markeredgecolor=self._COLORS["accent"],
        )

        ax.fill_between(
            range(len(monthly)), profits, 0,
            where=(profits >= 0), alpha=0.1, color=self._COLORS["accent"],
            interpolate=True,
        )
        ax.fill_between(
            range(len(monthly)), profits, 0,
            where=(profits < 0), alpha=0.1, color=self._COLORS["danger"],
            interpolate=True,
        )
        ax.axhline(y=0, color="#9CA3AF", linestyle="-", linewidth=0.8)

        tick_positions = range(0, len(monthly), 3)
        ax.set_xticks(list(tick_positions))
        ax.set_xticklabels(
            [monthly["YearMonth"].iloc[i] for i in tick_positions],
            rotation=45, ha="right",
        )

        ax.set_title("Monthly Profit Trend", pad=15)
        ax.set_xlabel("Month")
        ax.set_ylabel("Profit ($)")
        self._format_currency_axis(ax)
        fig.tight_layout()
        path = self._save_chart(fig, "monthly_profit_line.png")
        print(f"    [OK] Monthly Profit Line -> {path}")
        return path

    def sales_by_category_bar(self) -> str:
        """Generate a sales-by-category bar chart."""
        cat_sales = (
            self._df.groupby("Category")["Sales"]
            .sum()
            .sort_values(ascending=True)
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(
            cat_sales.index, cat_sales.values,
            color=self._PALETTE[:len(cat_sales)],
            edgecolor="white", linewidth=0.5, height=0.6,
        )

        for bar in bars:
            width = bar.get_width()
            ax.text(
                width + cat_sales.max() * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"${width:,.0f}", va="center", ha="left",
                fontsize=10, fontweight="bold", color="#374151",
            )

        ax.set_title("Sales by Category", pad=15)
        ax.set_xlabel("Total Sales ($)")
        self._format_currency_axis(ax, axis="x")
        ax.set_xlim(0, cat_sales.max() * 1.15)
        fig.tight_layout()
        path = self._save_chart(fig, "sales_by_category_bar.png")
        print(f"    [OK] Sales by Category -> {path}")
        return path

    def top_products_bar(self, n: int = 10) -> str:
        """Generate a top-N products bar chart."""
        top = (
            self._df.groupby("Product Name")["Sales"]
            .sum()
            .nlargest(n)
            .sort_values(ascending=True)
        )

        fig, ax = plt.subplots(figsize=(12, 7))
        colors = [self._PALETTE[i % len(self._PALETTE)] for i in range(len(top))]
        bars = ax.barh(
            range(len(top)), top.values,
            color=colors, edgecolor="white", linewidth=0.5, height=0.65,
        )
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top.index, fontsize=9)

        for bar in bars:
            width = bar.get_width()
            ax.text(
                width + top.max() * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"${width:,.0f}", va="center", ha="left",
                fontsize=9, color="#374151",
            )

        ax.set_title(f"Top {n} Products by Sales", pad=15)
        ax.set_xlabel("Total Sales ($)")
        self._format_currency_axis(ax, axis="x")
        ax.set_xlim(0, top.max() * 1.18)
        fig.tight_layout()
        path = self._save_chart(fig, "top_products_bar.png")
        print(f"    [OK] Top Products -> {path}")
        return path

    def region_sales_bar(self) -> str:
        """Generate a region-wise sales bar chart."""
        region = (
            self._df.groupby("Region")
            .agg({"Sales": "sum", "Profit": "sum"})
            .sort_values("Sales", ascending=False)
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(region))
        width = 0.35

        ax.bar(
            x - width / 2, region["Sales"], width,
            label="Sales", color=self._COLORS["primary"],
            edgecolor="white", linewidth=0.5,
        )
        ax.bar(
            x + width / 2, region["Profit"], width,
            label="Profit", color=self._COLORS["accent"],
            edgecolor="white", linewidth=0.5,
        )

        ax.set_xticks(x)
        ax.set_xticklabels(region.index, fontsize=11)
        ax.set_title("Sales & Profit by Region", pad=15)
        ax.set_ylabel("Amount ($)")
        self._format_currency_axis(ax)
        ax.legend(frameon=True, fancybox=True, shadow=False)
        fig.tight_layout()
        path = self._save_chart(fig, "region_sales_bar.png")
        print(f"    [OK] Region Sales -> {path}")
        return path

    def profit_distribution_histogram(self) -> str:
        """Generate a profit distribution histogram."""
        fig, ax = plt.subplots(figsize=(10, 6))

        profits = self._df["Profit"].values
        ax.hist(
            profits, bins=50, color=self._COLORS["secondary"],
            edgecolor="white", linewidth=0.5, alpha=0.85,
        )
        ax.axvline(
            x=np.mean(profits), color=self._COLORS["danger"],
            linestyle="--", linewidth=2, label=f"Mean: ${np.mean(profits):,.2f}",
        )
        ax.axvline(
            x=np.median(profits), color=self._COLORS["warning"],
            linestyle="--", linewidth=2, label=f"Median: ${np.median(profits):,.2f}",
        )

        ax.set_title("Profit Distribution", pad=15)
        ax.set_xlabel("Profit ($)")
        ax.set_ylabel("Frequency")
        ax.legend(frameon=True, fancybox=True)
        fig.tight_layout()
        path = self._save_chart(fig, "profit_distribution_histogram.png")
        print(f"    [OK] Profit Distribution -> {path}")
        return path

    def sales_vs_profit_scatter(self) -> str:
        """Generate a Sales vs. Profit scatter plot."""
        fig, ax = plt.subplots(figsize=(10, 7))

        categories = self._df["Category"].unique()
        for i, cat in enumerate(categories):
            mask = self._df["Category"] == cat
            ax.scatter(
                self._df.loc[mask, "Sales"],
                self._df.loc[mask, "Profit"],
                c=self._PALETTE[i % len(self._PALETTE)],
                alpha=0.5, s=20, label=cat, edgecolors="none",
            )

        # Trend line
        sales = self._df["Sales"].values
        profit = self._df["Profit"].values
        z = np.polyfit(sales, profit, 1)
        p = np.poly1d(z)
        x_line = np.linspace(sales.min(), sales.max(), 100)
        ax.plot(x_line, p(x_line), "--", color="#9CA3AF", linewidth=1.5,
                label="Trend Line")
        ax.axhline(y=0, color="#D1D5DB", linestyle="-", linewidth=0.8)

        ax.set_title("Sales vs. Profit", pad=15)
        ax.set_xlabel("Sales ($)")
        ax.set_ylabel("Profit ($)")
        ax.legend(frameon=True, fancybox=True, markerscale=2)
        self._format_currency_axis(ax)
        self._format_currency_axis(ax, axis="x")
        fig.tight_layout()
        path = self._save_chart(fig, "sales_vs_profit_scatter.png")
        print(f"    [OK] Sales vs Profit -> {path}")
        return path

    def category_pie_chart(self) -> str:
        """Generate a category sales distribution pie chart."""
        cat_sales = self._df.groupby("Category")["Sales"].sum().sort_values(ascending=False)

        fig, ax = plt.subplots(figsize=(9, 7))
        wedges, texts, autotexts = ax.pie(
            cat_sales.values,
            labels=cat_sales.index,
            colors=self._PIE_COLORS[:len(cat_sales)],
            autopct="%1.1f%%",
            startangle=140,
            pctdistance=0.75,
            wedgeprops={"edgecolor": "white", "linewidth": 2},
        )

        for text in texts:
            text.set_fontsize(11)
            text.set_fontweight("bold")
        for autotext in autotexts:
            autotext.set_fontsize(10)
            autotext.set_color("white")
            autotext.set_fontweight("bold")

        centre_circle = plt.Circle((0, 0), 0.50, fc="#FAFBFC")
        ax.add_artist(centre_circle)
        ax.set_title("Sales Distribution by Category", pad=20, fontsize=14)
        fig.tight_layout()
        path = self._save_chart(fig, "category_pie_chart.png")
        print(f"    [OK] Category Pie Chart -> {path}")
        return path

    # ========================================================================
    #  Convenience Method
    # ========================================================================

    def generate_all_charts(self) -> list[str]:
        """Generate all charts and return list of saved file paths."""
        print("  > Generating all charts...")
        paths = [
            self.monthly_sales_line(),
            self.monthly_profit_line(),
            self.sales_by_category_bar(),
            self.top_products_bar(),
            self.region_sales_bar(),
            self.profit_distribution_histogram(),
            self.sales_vs_profit_scatter(),
            self.category_pie_chart(),
        ]
        print(f"\n  [OK] {len(paths)} charts saved to {CHARTS_DIR}")
        return paths
