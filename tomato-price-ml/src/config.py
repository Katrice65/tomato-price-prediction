
"""Single source of truth for project paths and dataset settings."""

from pathlib import Path

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Dataset paths
RAW_DATA_PATH = (
    RAW_DATA_DIR / "tomato_retail_prices_2020_2026 - Sheet1.csv"
)

CLEAN_DATA_PATH = INTERIM_DATA_DIR / "tomato_clean.csv"

# Dataset columns
DATE_COLUMN = "date"
TARGET_COLUMN = "price"

# Columns to remove
DROP_COLUMNS = ["usdprice"]

# Columns used for sorting
SORT_COLUMNS = ["market", "date"]
