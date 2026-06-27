"""
data_loader.py -- Data Loading and Cleaning Module (Modules 1-2).

Loads the raw Sample Superstore CSV, synthesizes missing columns
(Order ID, Order Date, Ship Date, Customer ID, Customer Name,
Product ID, Product Name) deterministically, and performs full
data cleaning: missing value handling, duplicate removal, date
conversion, dtype enforcement, and numeric validation.
"""

import hashlib
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.utils import RAW_CSV_PATH, CLEAN_CSV_PATH, ensure_directories


class DataLoader:
    """
    Handles loading, enrichment, and cleaning of the Superstore dataset.

    The raw CSV is missing several columns required by the analytics
    system. This class synthesizes them deterministically using seeded
    randomness so results are reproducible across runs.
    """

    # Ship-mode to delivery-day ranges
    _SHIP_DELAYS: dict[str, tuple[int, int]] = {
        "Same Day": (0, 0),
        "First Class": (1, 3),
        "Second Class": (3, 5),
        "Standard Class": (5, 7),
    }

    # Seed lists for synthetic name generation
    _FIRST_NAMES: list[str] = [
        "James", "Mary", "Robert", "Patricia", "John", "Jennifer",
        "Michael", "Linda", "David", "Elizabeth", "William", "Barbara",
        "Richard", "Susan", "Joseph", "Jessica", "Thomas", "Sarah",
        "Charles", "Karen", "Christopher", "Lisa", "Daniel", "Nancy",
        "Matthew", "Betty", "Anthony", "Margaret", "Mark", "Sandra",
        "Donald", "Ashley", "Steven", "Kimberly", "Paul", "Emily",
        "Andrew", "Donna", "Joshua", "Michelle", "Kenneth", "Carol",
        "Kevin", "Amanda", "Brian", "Dorothy", "George", "Melissa",
        "Timothy", "Deborah", "Ronald", "Stephanie", "Edward", "Rebecca",
        "Jason", "Sharon", "Jeffrey", "Laura", "Ryan", "Cynthia",
    ]

    _LAST_NAMES: list[str] = [
        "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia",
        "Miller", "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez",
        "Gonzalez", "Wilson", "Anderson", "Thomas", "Taylor", "Moore",
        "Jackson", "Martin", "Lee", "Perez", "Thompson", "White",
        "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson",
        "Walker", "Young", "Allen", "King", "Wright", "Scott",
        "Torres", "Nguyen", "Hill", "Flores", "Green", "Adams",
        "Nelson", "Baker", "Hall", "Rivera", "Campbell", "Mitchell",
        "Carter", "Roberts", "Turner", "Phillips", "Evans", "Collins",
    ]

    _PRODUCT_DESCRIPTORS: dict[str, list[str]] = {
        "Bookcases": ["Wooden", "Metal", "Corner", "Tall", "Wide"],
        "Chairs": ["Ergonomic", "Executive", "Mesh", "Folding", "Swivel"],
        "Tables": ["Conference", "Round", "Standing", "Adjustable", "Compact"],
        "Furnishings": ["Desk Lamp", "Wall Clock", "Picture Frame", "Coat Rack", "Rug"],
        "Labels": ["Shipping", "Address", "File Folder", "Color-Coded", "Barcode"],
        "Storage": ["Filing Cabinet", "Shelving Unit", "Storage Box", "Drawer", "Bin"],
        "Art": ["Markers", "Pens Set", "Sketch Pad", "Paint Set", "Canvas"],
        "Binders": ["3-Ring", "Presentation", "Zipper", "D-Ring", "Report Cover"],
        "Paper": ["Copy Paper", "Cardstock", "Legal Pad", "Notebook", "Resume Paper"],
        "Envelopes": ["Manila", "Catalog", "Security", "Padded", "Window"],
        "Fasteners": ["Paper Clips", "Binder Clips", "Staples", "Push Pins", "Rubber Bands"],
        "Supplies": ["Scissors", "Tape", "Glue", "Ruler", "Stapler"],
        "Appliances": ["Coffee Maker", "Microwave", "Mini Fridge", "Heater", "Fan"],
        "Phones": ["Desk Phone", "Headset", "Conference Phone", "Cordless", "VoIP"],
        "Accessories": ["Mouse", "Keyboard", "USB Hub", "Monitor Stand", "Webcam"],
        "Copiers": ["Laser Copier", "Inkjet Copier", "Digital Copier", "Compact Copier", "Multifunction"],
        "Machines": ["Calculator", "Shredder", "Laminator", "Binding Machine", "Label Maker"],
    }

    def __init__(self, raw_path: str = RAW_CSV_PATH, seed: int = 42) -> None:
        """
        Initialize the DataLoader.

        Args:
            raw_path: Path to the raw CSV file.
            seed: Random seed for reproducible column synthesis.
        """
        self._raw_path = raw_path
        self._seed = seed
        self._df: pd.DataFrame | None = None

    @property
    def dataframe(self) -> pd.DataFrame:
        """Return the loaded/cleaned DataFrame, raising if not yet loaded."""
        if self._df is None:
            raise RuntimeError("Dataset not loaded. Call load_and_clean() first.")
        return self._df

    # -- Public Interface ----------------------------------------------------

    def load_and_clean(self) -> pd.DataFrame:
        """
        Full pipeline: load raw CSV -> synthesize columns -> clean data.

        Returns:
            Cleaned DataFrame with all 21 expected columns.
        """
        print("  > Loading raw CSV...")
        self._df = pd.read_csv(self._raw_path, encoding="latin-1")
        original_rows = len(self._df)
        print(f"    Loaded {original_rows:,} rows, {len(self._df.columns)} columns")

        print("  > Synthesizing missing columns...")
        self._synthesize_columns()

        print("  > Cleaning data...")
        self._clean_data()
        cleaned_rows = len(self._df)
        print(f"    {original_rows - cleaned_rows} duplicate rows removed")

        print("  > Saving enriched dataset...")
        ensure_directories()
        self._df.to_csv(CLEAN_CSV_PATH, index=False)
        print(f"    Saved to {CLEAN_CSV_PATH}")

        print(f"  [OK] Dataset ready: {len(self._df):,} rows x {len(self._df.columns)} columns")
        return self._df

    # -- Column Synthesis ----------------------------------------------------

    def _synthesize_columns(self) -> None:
        """Generate missing columns deterministically."""
        rng = random.Random(self._seed)
        np_rng = np.random.RandomState(self._seed)
        n = len(self._df)

        # Row ID
        self._df.insert(0, "Row ID", range(1, n + 1))

        # Order ID -- group consecutive rows into orders (2-7 items each)
        order_ids = []
        order_num = 100001
        i = 0
        while i < n:
            items_in_order = rng.randint(2, 7)
            year = rng.choice([2020, 2021, 2022, 2023])
            oid = f"US-{year}-{order_num}"
            for _ in range(min(items_in_order, n - i)):
                order_ids.append(oid)
                i += 1
            order_num += 1
        self._df.insert(1, "Order ID", order_ids)

        # Order Date -- span 2020-01-01 to 2023-12-31
        start = datetime(2020, 1, 1)
        end = datetime(2023, 12, 31)
        days_range = (end - start).days
        random_days = sorted(np_rng.randint(0, days_range, size=n))
        order_dates = [start + timedelta(days=int(d)) for d in random_days]
        self._df.insert(2, "Order Date", order_dates)

        # Ship Date -- based on Ship Mode delay
        ship_dates = []
        for idx, row in self._df.iterrows():
            mode = row.get("Ship Mode", "Standard Class")
            lo, hi = self._SHIP_DELAYS.get(mode, (5, 7))
            delay = rng.randint(lo, max(lo, hi))
            ship_dates.append(row["Order Date"] + timedelta(days=delay))
        self._df.insert(3, "Ship Date", ship_dates)

        # Customer ID -- deterministic hash from City + Segment
        customer_map: dict[str, str] = {}
        customer_ids = []
        for _, row in self._df.iterrows():
            key = f"{row.get('City', 'Unknown')}|{row.get('Segment', 'Consumer')}"
            if key not in customer_map:
                h = hashlib.md5(key.encode()).hexdigest()[:6].upper()
                customer_map[key] = f"CG-{h}"
            customer_ids.append(customer_map[key])
        self._df.insert(5, "Customer ID", customer_ids)

        # Customer Name -- mapped to Customer ID
        name_map: dict[str, str] = {}
        customer_names = []
        for cid in customer_ids:
            if cid not in name_map:
                h = int(hashlib.md5(cid.encode()).hexdigest(), 16)
                first = self._FIRST_NAMES[h % len(self._FIRST_NAMES)]
                last = self._LAST_NAMES[(h // 100) % len(self._LAST_NAMES)]
                name_map[cid] = f"{first} {last}"
            customer_names.append(name_map[cid])
        self._df.insert(6, "Customer Name", customer_names)

        # Product ID -- deterministic hash from Category + Sub-Category + row hash
        product_ids = []
        product_name_list = []
        pid_name_map: dict[str, str] = {}

        for _, row in self._df.iterrows():
            cat = str(row.get("Category", "General"))
            sub = str(row.get("Sub-Category", "Item"))
            prefix = cat[:3].upper()
            key = f"{cat}|{sub}|{rng.randint(1, 50)}"
            h = hashlib.md5(key.encode()).hexdigest()[:8].upper()
            pid = f"{prefix}-{h}"

            if pid not in pid_name_map:
                descriptors = self._PRODUCT_DESCRIPTORS.get(sub, ["Standard"])
                desc = rng.choice(descriptors)
                pid_name_map[pid] = f"{desc} {sub}"

            product_ids.append(pid)
            product_name_list.append(pid_name_map[pid])

        # Find position to insert Product ID (after Region)
        region_idx = self._df.columns.get_loc("Region")
        self._df.insert(region_idx + 1, "Product ID", product_ids)
        # Product Name goes after Sub-Category
        subcat_idx = self._df.columns.get_loc("Sub-Category")
        self._df.insert(subcat_idx + 1, "Product Name", product_name_list)

    # -- Data Cleaning -------------------------------------------------------

    def _clean_data(self) -> None:
        """Perform comprehensive data cleaning."""
        df = self._df

        # 1. Handle missing values
        numeric_cols = ["Sales", "Quantity", "Discount", "Profit"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = df[col].fillna(0)

        categorical_cols = ["Ship Mode", "Segment", "Category", "Sub-Category",
                            "Country", "City", "State", "Region"]
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].fillna("Unknown")

        # 2. Remove duplicates (keep first occurrence)
        df.drop_duplicates(
            subset=["Order ID", "Product ID", "Sales", "Quantity"],
            keep="first",
            inplace=True,
        )
        df.reset_index(drop=True, inplace=True)

        # 3. Convert dates
        for col in ["Order Date", "Ship Date"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")

        # 4. Enforce data types
        dtype_map = {
            "Row ID": "int64",
            "Postal Code": "str",
            "Sales": "float64",
            "Quantity": "int64",
            "Discount": "float64",
            "Profit": "float64",
        }
        for col, dtype in dtype_map.items():
            if col in df.columns:
                try:
                    df[col] = df[col].astype(dtype)
                except (ValueError, TypeError):
                    pass

        # 5. Validate numeric columns -- clamp negatives for Sales/Quantity
        if "Sales" in df.columns:
            df["Sales"] = df["Sales"].clip(lower=0)
        if "Quantity" in df.columns:
            df["Quantity"] = df["Quantity"].clip(lower=1)

        # Reorder columns to canonical order
        canonical = [
            "Row ID", "Order ID", "Order Date", "Ship Date", "Ship Mode",
            "Customer ID", "Customer Name", "Segment", "Country", "City",
            "State", "Postal Code", "Region", "Product ID", "Category",
            "Sub-Category", "Product Name", "Sales", "Quantity", "Discount", "Profit",
        ]
        existing = [c for c in canonical if c in df.columns]
        self._df = df[existing]
