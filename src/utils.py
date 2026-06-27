"""
utils.py -- Utility functions for the Sales Analytics System.

Provides path helpers, formatting utilities, input validation,
and table printing for the interactive CLI.
"""

import os
from typing import Any


# -- Project Paths -----------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
CHARTS_DIR = os.path.join(PROJECT_ROOT, "charts")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

RAW_CSV_PATH = os.path.join(PROJECT_ROOT, "SampleSuperstore.csv")
CLEAN_CSV_PATH = os.path.join(DATA_DIR, "sample_superstore.csv")
DB_PATH = os.path.join(DATA_DIR, "sales.db")
MODEL_PATH = os.path.join(MODELS_DIR, "forecasting_model.pkl")
REPORT_PATH = os.path.join(REPORTS_DIR, "sales_report.csv")


def ensure_directories() -> None:
    """Create all required project directories if they don't exist."""
    for directory in [DATA_DIR, MODELS_DIR, CHARTS_DIR, REPORTS_DIR]:
        os.makedirs(directory, exist_ok=True)


# -- Formatting Helpers ------------------------------------------------------

def currency(value: float) -> str:
    """Format a numeric value as USD currency."""
    return f"${value:,.2f}"


def percentage(value: float) -> str:
    """Format a numeric value as a percentage."""
    return f"{value:.2f}%"


def separator(char: str = "=", length: int = 60) -> str:
    """Return a separator line."""
    return char * length


def header(title: str, char: str = "=", length: int = 60) -> str:
    """Return a formatted header with separators."""
    sep = separator(char, length)
    return f"\n{sep}\n  {title}\n{sep}"


def sub_header(title: str, char: str = "-", length: int = 50) -> str:
    """Return a formatted sub-header."""
    sep = separator(char, length)
    return f"\n{sep}\n  {title}\n{sep}"


# -- Table Printing ----------------------------------------------------------

def print_table(headers: list[str], rows: list[list[Any]],
                max_col_width: int = 30) -> None:
    """
    Print a formatted ASCII table to the console.

    Args:
        headers: Column header names.
        rows: List of row data (each row is a list of values).
        max_col_width: Maximum width for any column.
    """
    if not rows:
        print("  (No data to display)")
        return

    # Calculate column widths
    col_widths: list[int] = []
    for i, h in enumerate(headers):
        max_w = len(str(h))
        for row in rows:
            if i < len(row):
                max_w = max(max_w, len(str(row[i])))
        col_widths.append(min(max_w, max_col_width))

    # Build format string
    fmt = "  " + " | ".join(f"{{:<{w}}}" for w in col_widths)
    sep_line = "  " + "-+-".join("-" * w for w in col_widths)

    # Print
    print(fmt.format(*[str(h)[:max_col_width] for h in headers]))
    print(sep_line)
    for row in rows:
        truncated = [str(v)[:max_col_width] for v in row]
        while len(truncated) < len(headers):
            truncated.append("")
        print(fmt.format(*truncated))


# -- Input Validation --------------------------------------------------------

def get_input(prompt: str, required: bool = True) -> str:
    """Get string input from user with optional requirement."""
    while True:
        value = input(f"  {prompt}: ").strip()
        if value or not required:
            return value
        print("  [!] This field is required. Please try again.")


def get_float(prompt: str, default: float | None = None) -> float:
    """Get a float input from user with optional default."""
    while True:
        suffix = f" [{default}]" if default is not None else ""
        raw = input(f"  {prompt}{suffix}: ").strip()
        if not raw and default is not None:
            return default
        try:
            return float(raw)
        except ValueError:
            print("  [!] Please enter a valid number.")


def get_int(prompt: str, default: int | None = None) -> int:
    """Get an integer input from user with optional default."""
    while True:
        suffix = f" [{default}]" if default is not None else ""
        raw = input(f"  {prompt}{suffix}: ").strip()
        if not raw and default is not None:
            return default
        try:
            return int(raw)
        except ValueError:
            print("  [!] Please enter a valid integer.")


def get_choice(prompt: str, valid: list[str]) -> str:
    """Get a choice from a list of valid options."""
    options_str = ", ".join(valid)
    while True:
        raw = input(f"  {prompt} ({options_str}): ").strip()
        if raw in valid:
            return raw
        print(f"  [!] Please choose from: {options_str}")


def confirm(prompt: str = "Continue?") -> bool:
    """Ask for yes/no confirmation."""
    raw = input(f"  {prompt} (y/n): ").strip().lower()
    return raw in ("y", "yes")
