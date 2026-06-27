"""
main.py -- Main Application Entry Point (Modules 8-9).

Provides an interactive console menu that orchestrates all modules
of the Sales Analytics System: data loading, database CRUD, analytics,
visualization, ML forecasting, and report generation.
"""

import os
import sys
from datetime import datetime

import pandas as pd

# Add project root to path for clean imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import DataLoader
from src.database import DatabaseManager
from src.analytics import SalesAnalytics
from src.visualization import SalesVisualizer
from src.forecasting import SalesForecaster
from src.utils import (
    header, sub_header, separator, print_table, currency, percentage,
    get_input, get_float, get_int, get_choice, confirm,
    ensure_directories, CLEAN_CSV_PATH, REPORT_PATH, CHARTS_DIR,
)


class SalesSystem:
    """
    Main application class that orchestrates the entire Sales Analytics
    System through an interactive console menu.
    """

    def __init__(self) -> None:
        """Initialize the system with empty module references."""
        self._loader: DataLoader | None = None
        self._db: DatabaseManager | None = None
        self._analytics: SalesAnalytics | None = None
        self._visualizer: SalesVisualizer | None = None
        self._forecaster: SalesForecaster | None = None
        self._df: pd.DataFrame | None = None
        ensure_directories()

    @property
    def _data_loaded(self) -> bool:
        """Check if data has been loaded."""
        return self._df is not None

    def _require_data(self) -> bool:
        """Ensure data is loaded before proceeding."""
        if not self._data_loaded:
            print("\n  [!] Dataset not loaded. Please load the dataset first (Option 1).")
            return False
        return True

    def _require_db(self) -> bool:
        """Ensure database is initialized."""
        if self._db is None:
            print("\n  [!] Database not initialized. Import into SQL first (Option 2).")
            return False
        return True

    # ========================================================================
    #  Menu Display
    # ========================================================================

    def _show_menu(self) -> None:
        """Display the main menu."""
        print(header("Sales Analytics System"))
        status = "[OK] Loaded" if self._data_loaded else "[X] Not loaded"
        print(f"  Dataset Status: {status}")
        print(separator("-", 40))
        options = [
            ("1", "Load Dataset"),
            ("2", "Import into SQL"),
            ("3", "View Orders"),
            ("4", "Add Order"),
            ("5", "Update Order"),
            ("6", "Delete Order"),
            ("7", "Data Analytics"),
            ("8", "SQL Reports"),
            ("9", "Generate Charts"),
            ("10", "Train Forecasting Model"),
            ("11", "Predict Future Sales"),
            ("12", "Export Reports"),
            ("13", "Exit"),
        ]
        for num, label in options:
            print(f"  {num:>2}. {label}")
        print(separator("-", 40))

    # ========================================================================
    #  Option 1 -- Load Dataset
    # ========================================================================

    def _load_dataset(self) -> None:
        """Load and clean the Superstore dataset."""
        print(header("LOADING DATASET"))
        try:
            self._loader = DataLoader()
            self._df = self._loader.load_and_clean()
            self._analytics = SalesAnalytics(self._df)
            self._visualizer = SalesVisualizer(self._df)
            self._forecaster = SalesForecaster(self._df)
        except FileNotFoundError as e:
            print(f"\n  [X] Error: {e}")
        except Exception as e:
            print(f"\n  [X] Failed to load dataset: {e}")

    # ========================================================================
    #  Option 2 -- Import into SQL
    # ========================================================================

    def _import_to_sql(self) -> None:
        """Import the loaded dataset into SQLite."""
        if not self._require_data():
            return

        print(header("IMPORTING INTO SQL DATABASE"))
        try:
            self._db = DatabaseManager()
            self._db.create_tables()
            self._db.import_from_dataframe(self._df)
            print(f"  Total records in DB: {self._db.count_orders():,}")
        except Exception as e:
            print(f"\n  [X] Import failed: {e}")

    # ========================================================================
    #  Option 3 -- View Orders
    # ========================================================================

    def _view_orders(self) -> None:
        """View orders with pagination and search."""
        if not self._require_db():
            return

        print(header("VIEW ORDERS"))
        print("  1. Browse all orders")
        print("  2. Search orders")

        choice = get_input("Choose option (1/2)")

        if choice == "2":
            keyword = get_input("Search keyword")
            orders = self._db.search_orders(keyword)
            if not orders:
                print("  No matching orders found.")
                return
            self._display_orders(orders)
        else:
            page = 0
            page_size = 15
            total = self._db.count_orders()
            while True:
                orders = self._db.view_orders(limit=page_size, offset=page * page_size)
                if not orders:
                    print("  No more orders.")
                    break

                start = page * page_size + 1
                end = min(start + page_size - 1, total)
                print(f"\n  Showing orders {start}-{end} of {total:,}")
                self._display_orders(orders)

                print("\n  [N]ext  [P]revious  [Q]uit")
                nav = get_input("Navigate", required=False).lower()
                if nav == "n":
                    if end < total:
                        page += 1
                    else:
                        print("  Already on the last page.")
                elif nav == "p":
                    if page > 0:
                        page -= 1
                    else:
                        print("  Already on the first page.")
                else:
                    break

    def _display_orders(self, orders: list[dict]) -> None:
        """Display a list of orders in table format."""
        headers = ["Row ID", "Order ID", "Customer", "Category",
                    "Product", "Sales", "Profit"]
        rows = []
        for o in orders:
            rows.append([
                o.get("row_id", ""),
                o.get("order_id", ""),
                o.get("customer_name", "")[:20],
                o.get("category", ""),
                o.get("product_name", "")[:25],
                currency(o.get("sales", 0)),
                currency(o.get("profit", 0)),
            ])
        print_table(headers, rows)

    # ========================================================================
    #  Option 4 -- Add Order
    # ========================================================================

    def _add_order(self) -> None:
        """Add a new order interactively."""
        if not self._require_db():
            return

        print(header("ADD NEW ORDER"))
        try:
            order_data = {
                "order_id": get_input("Order ID (e.g., US-2023-100001)"),
                "order_date": get_input("Order Date (YYYY-MM-DD)"),
                "ship_date": get_input("Ship Date (YYYY-MM-DD)"),
                "ship_mode": get_choice("Ship Mode",
                    ["Standard Class", "Second Class", "First Class", "Same Day"]),
                "customer_id": get_input("Customer ID"),
                "customer_name": get_input("Customer Name"),
                "segment": get_choice("Segment",
                    ["Consumer", "Corporate", "Home Office"]),
                "country": get_input("Country"),
                "city": get_input("City"),
                "state": get_input("State"),
                "postal_code": get_input("Postal Code"),
                "region": get_choice("Region", ["West", "East", "Central", "South"]),
                "product_id": get_input("Product ID"),
                "category": get_choice("Category",
                    ["Furniture", "Office Supplies", "Technology"]),
                "sub_category": get_input("Sub-Category"),
                "product_name": get_input("Product Name"),
                "sales": get_float("Sales"),
                "quantity": get_int("Quantity"),
                "discount": get_float("Discount", default=0.0),
                "profit": get_float("Profit"),
            }

            row_id = self._db.add_order(order_data)
            print(f"\n  [OK] Order added successfully (Row ID: {row_id})")
        except Exception as e:
            print(f"\n  [X] Failed to add order: {e}")

    # ========================================================================
    #  Option 5 -- Update Order
    # ========================================================================

    def _update_order(self) -> None:
        """Update an existing order."""
        if not self._require_db():
            return

        print(header("UPDATE ORDER"))
        row_id = get_int("Enter Row ID to update")

        order = self._db.get_order_by_id(row_id)
        if not order:
            print(f"  [!] Order with Row ID {row_id} not found.")
            return

        print(f"\n  Current order: {order['order_id']} -- {order['product_name']}")
        print("  Press Enter to keep current value.\n")

        updates: dict = {}
        fields = [
            ("sales", "Sales", "float"),
            ("quantity", "Quantity", "int"),
            ("discount", "Discount", "float"),
            ("profit", "Profit", "float"),
            ("customer_name", "Customer Name", "str"),
            ("city", "City", "str"),
            ("state", "State", "str"),
        ]

        for field, label, dtype in fields:
            current = order.get(field, "")
            raw = input(f"  {label} [{current}]: ").strip()
            if raw:
                if dtype == "float":
                    updates[field] = float(raw)
                elif dtype == "int":
                    updates[field] = int(raw)
                else:
                    updates[field] = raw

        if updates:
            if self._db.update_order(row_id, updates):
                print(f"\n  [OK] Order {row_id} updated successfully")
            else:
                print(f"\n  [X] Failed to update order {row_id}")
        else:
            print("\n  No changes made.")

    # ========================================================================
    #  Option 6 -- Delete Order
    # ========================================================================

    def _delete_order(self) -> None:
        """Delete an order by Row ID."""
        if not self._require_db():
            return

        print(header("DELETE ORDER"))
        row_id = get_int("Enter Row ID to delete")

        order = self._db.get_order_by_id(row_id)
        if not order:
            print(f"  [!] Order with Row ID {row_id} not found.")
            return

        print(f"\n  Order: {order['order_id']} -- {order['product_name']}")
        print(f"  Sales: {currency(order.get('sales', 0))}")

        if confirm("Delete this order?"):
            if self._db.delete_order(row_id):
                print(f"\n  [OK] Order {row_id} deleted successfully")
            else:
                print(f"\n  [X] Failed to delete order {row_id}")
        else:
            print("\n  Cancelled.")

    # ========================================================================
    #  Option 7 -- Data Analytics (Modules 3 + 4)
    # ========================================================================

    def _data_analytics(self) -> None:
        """Run EDA and statistical analysis."""
        if not self._require_data():
            return

        print(header("DATA ANALYTICS"))
        print("  1. Full EDA Summary")
        print("  2. NumPy Statistics")
        print("  3. State-wise Sales")
        print("  4. All of the above")

        choice = get_input("Choose option")

        if choice == "1":
            self._analytics.display_summary()
        elif choice == "2":
            self._analytics.display_statistics()
        elif choice == "3":
            self._analytics.display_state_sales()
        elif choice == "4":
            self._analytics.display_summary()
            self._analytics.display_statistics()
            self._analytics.display_state_sales()
        else:
            print("  [!] Invalid choice.")

    # ========================================================================
    #  Option 8 -- SQL Reports (Module 5)
    # ========================================================================

    def _sql_reports(self) -> None:
        """Display SQL-based analytics reports."""
        if not self._require_db():
            return

        print(header("SQL ANALYTICS REPORTS"))
        print("  1. Top Customers")
        print("  2. Highest Selling Products")
        print("  3. Revenue by Category")
        print("  4. Revenue by Region")
        print("  5. Monthly Revenue")
        print("  6. Average Profit by Category")
        print("  7. Most Profitable Cities")
        print("  8. Least Profitable Cities")
        print("  9. All Reports")

        choice = get_input("Choose report")

        report_methods = {
            "1": self._sql_top_customers,
            "2": self._sql_top_products,
            "3": self._sql_revenue_category,
            "4": self._sql_revenue_region,
            "5": self._sql_monthly_revenue,
            "6": self._sql_avg_profit,
            "7": self._sql_profitable_cities,
            "8": self._sql_least_profitable_cities,
        }

        if choice == "9":
            for method in report_methods.values():
                method()
        elif choice in report_methods:
            report_methods[choice]()
        else:
            print("  [!] Invalid choice.")

    def _sql_top_customers(self) -> None:
        print(sub_header("Top 10 Customers (SQL)"))
        rows = self._db.sql_top_customers()
        print_table(
            ["Customer Name", "Customer ID", "Total Sales", "Orders"],
            [[r["customer_name"], r["customer_id"],
              currency(r["total_sales"]), r["total_orders"]] for r in rows],
        )

    def _sql_top_products(self) -> None:
        print(sub_header("Top 10 Products (SQL)"))
        rows = self._db.sql_highest_selling_products()
        print_table(
            ["Product Name", "Total Sales", "Total Qty"],
            [[r["product_name"], currency(r["total_sales"]),
              r["total_quantity"]] for r in rows],
        )

    def _sql_revenue_category(self) -> None:
        print(sub_header("Revenue by Category (SQL)"))
        rows = self._db.sql_revenue_by_category()
        print_table(
            ["Category", "Revenue", "Profit", "Orders"],
            [[r["category"], currency(r["revenue"]),
              currency(r["profit"]), r["orders"]] for r in rows],
        )

    def _sql_revenue_region(self) -> None:
        print(sub_header("Revenue by Region (SQL)"))
        rows = self._db.sql_revenue_by_region()
        print_table(
            ["Region", "Revenue", "Profit", "Orders"],
            [[r["region"], currency(r["revenue"]),
              currency(r["profit"]), r["orders"]] for r in rows],
        )

    def _sql_monthly_revenue(self) -> None:
        print(sub_header("Monthly Revenue (SQL)"))
        rows = self._db.sql_monthly_revenue()
        print_table(
            ["Month", "Revenue", "Profit"],
            [[r["month"], currency(r["revenue"]),
              currency(r["profit"])] for r in rows[-12:]],
        )

    def _sql_avg_profit(self) -> None:
        print(sub_header("Average Profit by Category (SQL)"))
        rows = self._db.sql_average_profit()
        print_table(
            ["Category", "Avg Profit", "Avg Sales"],
            [[r["category"], currency(r["avg_profit"]),
              currency(r["avg_sales"])] for r in rows],
        )

    def _sql_profitable_cities(self) -> None:
        print(sub_header("Top 10 Most Profitable Cities (SQL)"))
        rows = self._db.sql_most_profitable_city()
        print_table(
            ["City", "State", "Total Profit", "Total Sales"],
            [[r["city"], r["state"], currency(r["total_profit"]),
              currency(r["total_sales"])] for r in rows],
        )

    def _sql_least_profitable_cities(self) -> None:
        print(sub_header("Top 10 Least Profitable Cities (SQL)"))
        rows = self._db.sql_least_profitable_city()
        print_table(
            ["City", "State", "Total Profit", "Total Sales"],
            [[r["city"], r["state"], currency(r["total_profit"]),
              currency(r["total_sales"])] for r in rows],
        )

    # ========================================================================
    #  Option 9 -- Generate Charts (Module 6)
    # ========================================================================

    def _generate_charts(self) -> None:
        """Generate all visualizations."""
        if not self._require_data():
            return

        print(header("GENERATING CHARTS"))
        try:
            paths = self._visualizer.generate_all_charts()
            print(f"\n  All {len(paths)} charts saved to: {CHARTS_DIR}")
        except Exception as e:
            print(f"\n  [X] Chart generation failed: {e}")

    # ========================================================================
    #  Option 10 -- Train Model (Module 7)
    # ========================================================================

    def _train_model(self) -> None:
        """Train the forecasting model."""
        if not self._require_data():
            return

        try:
            self._forecaster = SalesForecaster(self._df)
            self._forecaster.train()
        except Exception as e:
            print(f"\n  [X] Training failed: {e}")

    # ========================================================================
    #  Option 11 -- Predict Sales (Module 7)
    # ========================================================================

    def _predict_sales(self) -> None:
        """Interactive sales prediction."""
        if not self._require_data():
            return

        print(header("PREDICT FUTURE SALES"))

        if self._forecaster is None:
            self._forecaster = SalesForecaster(self._df)

        if not self._forecaster.is_trained:
            if not self._forecaster.load_model():
                print("  [!] No trained model. Please train first (Option 10).")
                return

        print("  Enter the following values for prediction:\n")
        try:
            input_data = {
                "Quantity": get_int("Quantity"),
                "Discount": get_float("Discount (0.0-1.0)", default=0.0),
                "Year": get_int("Year", default=datetime.now().year),
                "Month": get_int("Month (1-12)", default=datetime.now().month),
                "DayOfWeek": get_int("Day of Week (0=Mon, 6=Sun)", default=0),
                "Quarter": get_int("Quarter (1-4)", default=1),
                "DayOfYear": get_int("Day of Year (1-365)", default=1),
                "WeekOfYear": get_int("Week of Year (1-52)", default=1),
                "Category": get_choice("Category",
                    ["Furniture", "Office Supplies", "Technology"]),
                "Sub-Category": get_input("Sub-Category"),
                "Region": get_choice("Region", ["West", "East", "Central", "South"]),
                "Segment": get_choice("Segment",
                    ["Consumer", "Corporate", "Home Office"]),
                "Ship Mode": get_choice("Ship Mode",
                    ["Standard Class", "Second Class", "First Class", "Same Day"]),
            }

            prediction = self._forecaster.predict(input_data)
            print(f"\n  {'=' * 40}")
            print(f"  * Predicted Sales: {currency(prediction)}")
            print(f"  {'=' * 40}")
            print(f"  Model used: {self._forecaster.get_best_model_name()}")

        except Exception as e:
            print(f"\n  [X] Prediction failed: {e}")

    # ========================================================================
    #  Option 12 -- Export Reports (Module 8)
    # ========================================================================

    def _export_reports(self) -> None:
        """Generate and export comprehensive sales reports."""
        if not self._require_data():
            return

        print(header("EXPORTING REPORTS"))

        try:
            report_sections = []

            # Section 1: Revenue & Profit Summary
            summary_data = {
                "Metric": [
                    "Total Revenue", "Total Profit", "Total Orders",
                    "Average Order Value", "Average Discount", "Profit Margin",
                ],
                "Value": [
                    f"${self._analytics.total_revenue():,.2f}",
                    f"${self._analytics.total_profit():,.2f}",
                    str(self._analytics.total_orders()),
                    f"${self._analytics.avg_order_value():,.2f}",
                    f"{self._analytics.avg_discount() * 100:.2f}%",
                    f"{self._analytics.profit_margin():.2f}%",
                ],
            }
            summary_df = pd.DataFrame(summary_data)
            summary_df["Section"] = "Summary"
            report_sections.append(summary_df)

            # Section 2: Top Products
            top_products = self._analytics.top_products(10)
            top_products.columns = ["Metric", "Value"]
            top_products["Value"] = top_products["Value"].apply(
                lambda x: f"${x:,.2f}"
            )
            top_products["Section"] = "Top 10 Products"
            report_sections.append(top_products)

            # Section 3: Top Customers
            top_customers = self._analytics.customer_rankings(10)
            cust_report = pd.DataFrame({
                "Metric": top_customers["Customer Name"],
                "Value": top_customers["Sales"].apply(lambda x: f"${x:,.2f}"),
                "Section": "Top 10 Customers",
            })
            report_sections.append(cust_report)

            # Section 4: Monthly Statistics
            monthly = self._analytics.monthly_sales()
            monthly_report = pd.DataFrame({
                "Metric": monthly["YearMonth"],
                "Value": monthly["Total Sales"].apply(lambda x: f"${x:,.2f}"),
                "Section": "Monthly Sales",
            })
            report_sections.append(monthly_report)

            # Section 5: Forecast Results (if available)
            if self._forecaster and self._forecaster.is_trained:
                metrics = self._forecaster.get_metrics()
                forecast_rows = []
                for model_name, m in metrics.items():
                    for metric_name, value in m.items():
                        forecast_rows.append({
                            "Metric": f"{model_name} -- {metric_name}",
                            "Value": f"{value:.4f}",
                            "Section": "ML Forecast Results",
                        })
                forecast_df = pd.DataFrame(forecast_rows)
                report_sections.append(forecast_df)

            # Combine and save
            full_report = pd.concat(report_sections, ignore_index=True)
            full_report = full_report[["Section", "Metric", "Value"]]
            full_report.to_csv(REPORT_PATH, index=False)

            print(f"  [OK] Report exported to: {REPORT_PATH}")
            print(f"  [OK] Total entries: {len(full_report)}")

        except Exception as e:
            print(f"\n  [X] Report generation failed: {e}")

    # ========================================================================
    #  Main Loop
    # ========================================================================

    def run(self) -> None:
        """Start the interactive console menu."""
        print("\n" + "=" * 60)
        print("  SALES ANALYTICS & FORECASTING SYSTEM")
        print("  Built with Python | Pandas | NumPy | Matplotlib | sklearn")
        print("=" * 60)

        menu_actions = {
            "1": self._load_dataset,
            "2": self._import_to_sql,
            "3": self._view_orders,
            "4": self._add_order,
            "5": self._update_order,
            "6": self._delete_order,
            "7": self._data_analytics,
            "8": self._sql_reports,
            "9": self._generate_charts,
            "10": self._train_model,
            "11": self._predict_sales,
            "12": self._export_reports,
            "13": None,  # Exit
        }

        while True:
            self._show_menu()
            choice = input("\n  Enter your choice (1-13): ").strip()

            if choice == "13":
                print("\n  Thank you for using Sales Analytics System! Goodbye.\n")
                break
            elif choice in menu_actions:
                try:
                    menu_actions[choice]()
                except KeyboardInterrupt:
                    print("\n\n  Operation cancelled.")
                except Exception as e:
                    print(f"\n  [X] An error occurred: {e}")

                input("\n  Press Enter to continue...")
            else:
                print("  [!] Invalid choice. Please enter a number between 1 and 13.")


def main() -> None:
    """Entry point for the Sales Analytics System."""
    app = SalesSystem()
    app.run()


if __name__ == "__main__":
    main()
