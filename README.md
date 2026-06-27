#  Sales Analytics & Forecasting System

A production-quality, end-to-end **Sales Analytics & Forecasting System** built with Python. This project demonstrates real-world data science skills including database management, data cleaning, exploratory data analysis, statistical computing, data visualization, and machine learning — all wrapped in an interactive CLI application.

---

## * Features

| Module | Description |
|--------|-------------|
| **Database (SQLite)** | Full CRUD operations — add, view, update, delete, and search orders |
| **Data Cleaning** | Handle missing values, remove duplicates, convert types, validate data |
| **Exploratory Data Analysis** | Revenue, profit, product rankings, category/region/state breakdowns |
| **NumPy Statistics** | Mean, median, mode, std dev, variance, percentiles, correlation |
| **SQL Analytics** | Advanced SQL queries — top customers, cities, monthly revenue |
| **Data Visualization** | 8 professional Matplotlib charts saved as high-DPI PNGs |
| **Machine Learning** | Sales forecasting with Linear Regression & Random Forest |
| **Report Generation** | Comprehensive CSV reports with all analytics results |
| **Interactive CLI** | 13-option console menu for full system control |

---

##  Technologies

| Technology | Purpose |
|------------|---------|
| **Python 3.12** | Core programming language |
| **SQLite** | Relational database for structured data storage |
| **SQL** | Database queries and analytics |
| **Pandas** | Data manipulation and analysis |
| **NumPy** | Statistical computations |
| **Matplotlib** | Data visualization (no Seaborn) |
| **scikit-learn** | Machine learning models |
| **pickle** | Model serialization |
| **OOP** | Clean, modular architecture |

---

##  Folder Structure

```
Sales-Analytics-System/
├── data/
│   ├── sample_superstore.csv    # Enriched dataset
│   └── sales.db                 # SQLite database (generated)
├── models/
│   └── forecasting_model.pkl    # Best ML model (generated)
├── charts/                      # All PNG charts (generated)
│   ├── monthly_sales_line.png
│   ├── monthly_profit_line.png
│   ├── sales_by_category_bar.png
│   ├── top_products_bar.png
│   ├── region_sales_bar.png
│   ├── profit_distribution_histogram.png
│   ├── sales_vs_profit_scatter.png
│   └── category_pie_chart.png
├── reports/
│   └── sales_report.csv         # Generated analytics report
├── src/
│   ├── __init__.py
│   ├── database.py              # SQLite CRUD operations
│   ├── data_loader.py           # Data loading & cleaning
│   ├── analytics.py             # EDA & NumPy statistics
│   ├── visualization.py         # Matplotlib chart generation
│   ├── forecasting.py           # ML forecasting pipeline
│   ├── utils.py                 # Utility functions
│   └── main.py                  # CLI menu & report export
├── SampleSuperstore.csv         # Raw dataset
├── requirements.txt
├── README.md
└── .gitignore
```

---

##  Installation

### Prerequisites
- Python 3.10 or higher

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/Sales-Analytics-System.git
cd Sales-Analytics-System

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

---

##  Usage

### Start the Application

```bash
python src/main.py
```

### Interactive Menu

```
============================================================
  Sales Analytics System
============================================================
  Dataset Status: ✗ Not loaded
----------------------------------------
   1. Load Dataset
   2. Import into SQL
   3. View Orders
   4. Add Order
   5. Update Order
   6. Delete Order
   7. Data Analytics
   8. SQL Reports
   9. Generate Charts
  10. Train Forecasting Model
  11. Predict Future Sales
  12. Export Reports
  13. Exit
```

### Recommended Workflow

1. **Load Dataset** (Option 1) — Load and clean the Superstore CSV
2. **Import into SQL** (Option 2) — Import cleaned data into SQLite
3. **Data Analytics** (Option 7) — View EDA summary and statistics
4. **SQL Reports** (Option 8) — Run SQL-based analytics queries
5. **Generate Charts** (Option 9) — Create all 8 visualizations
6. **Train Model** (Option 10) — Train and compare ML models
7. **Predict Sales** (Option 11) — Make predictions with the trained model
8. **Export Reports** (Option 12) — Generate comprehensive CSV report

---

##  Dataset Information

**Source:** Kaggle Sample Superstore Dataset

The dataset contains retail sales data with the following columns:

| Column | Type | Description |
|--------|------|-------------|
| Row ID | Integer | Unique row identifier |
| Order ID | String | Unique order identifier |
| Order Date | Date | Date the order was placed |
| Ship Date | Date | Date the order was shipped |
| Ship Mode | String | Shipping method (Standard, First Class, etc.) |
| Customer ID | String | Unique customer identifier |
| Customer Name | String | Full customer name |
| Segment | String | Customer segment (Consumer, Corporate, Home Office) |
| Country | String | Customer country |
| City | String | Customer city |
| State | String | Customer state |
| Postal Code | String | Customer postal code |
| Region | String | Geographic region (West, East, Central, South) |
| Product ID | String | Unique product identifier |
| Category | String | Product category (Furniture, Office Supplies, Technology) |
| Sub-Category | String | Product sub-category |
| Product Name | String | Full product name |
| Sales | Float | Sale amount in USD |
| Quantity | Integer | Number of items |
| Discount | Float | Discount applied (0.0 - 1.0) |
| Profit | Float | Profit or loss in USD |

---

##  Machine Learning Pipeline

### Objective
Forecast future sales amounts using historical order data.

### Feature Engineering
- **Temporal features:** Year, Month, Day of Week, Quarter, Day of Year, Week of Year
- **Categorical encoding:** Category, Sub-Category, Region, Segment, Ship Mode (Label Encoded)
- **Numeric features:** Quantity, Discount

### Models Trained
| Model | Description |
|-------|-------------|
| **Linear Regression** | Baseline model for linear relationships |
| **Random Forest Regressor** | Ensemble model capturing non-linear patterns |

### Evaluation Metrics
| Metric | Description |
|--------|-------------|
| **MAE** | Mean Absolute Error — average prediction error |
| **RMSE** | Root Mean Squared Error — penalizes large errors |
| **R² Score** | Coefficient of determination — model fit quality |

### Model Selection
The model with the highest R² score is automatically selected and saved to `models/forecasting_model.pkl`.

---

##  Screenshots

> Charts are generated in the `charts/` folder when you run Option 9.

| Chart | Description |
|-------|-------------|
| `monthly_sales_line.png` | Monthly sales trend over time |
| `monthly_profit_line.png` | Monthly profit trend with positive/negative fills |
| `sales_by_category_bar.png` | Sales breakdown by product category |
| `top_products_bar.png` | Top 10 best-selling products |
| `region_sales_bar.png` | Sales and profit comparison by region |
| `profit_distribution_histogram.png` | Distribution of profit values |
| `sales_vs_profit_scatter.png` | Scatter plot with category coloring and trend line |
| `category_pie_chart.png` | Donut chart of sales distribution |

---

##  Future Improvements

- [ ] **Dashboard UI** — Build an interactive web dashboard with Streamlit or Dash
- [ ] **Time Series Models** — Add ARIMA/SARIMA/Prophet for time-series forecasting
- [ ] **Customer Segmentation** — K-Means clustering for customer groups
- [ ] **Anomaly Detection** — Identify unusual sales patterns
- [ ] **API Layer** — RESTful API with FastAPI for programmatic access
- [ ] **Automated Reports** — Scheduled report generation via cron/email
- [ ] **Advanced Visualizations** — Interactive charts with Plotly
- [ ] **Data Pipeline** — Automated ETL with data validation
- [ ] **Unit Tests** — Comprehensive test suite with pytest
- [ ] **Docker** — Containerized deployment

---

##  License

This project is open source and available under the [MIT License](LICENSE).

---

##  Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

**Built with  for data science learning and portfolio demonstration.**
