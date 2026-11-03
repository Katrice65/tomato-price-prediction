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
RAW_DATA_PATH = RAW_DATA_DIR / "tomato_retail_price_2020_2026.csv"
CLEAN_DATA_PATH = INTERIM_DATA_DIR / "tomato_clean.csv"
FEATURES_DATA_PATH = PROCESSED_DATA_DIR / "tomato_features.csv"

# Short aliases used in the team plan (phases.md) - same paths as above
RAW_FILE = RAW_DATA_PATH
INTERIM_FILE = CLEAN_DATA_PATH
PROCESSED_FILE = FEATURES_DATA_PATH

# Output directories
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

# Dataset columns
DATE_COLUMN = "date"
TARGET_COLUMN = "price"
TARGET = TARGET_COLUMN  # alias used in the team plan
MARKET_COLUMN = "market"

# Markets in the raw file: one per region, each with all 74 months (D02)
SELECTED_MARKETS = [
    "Metro Manila",     # National Capital region
    "Ilocos Norte",     # Region I
    "Batangas",         # Region IV-A
    "Masbate",          # Region V
    "Iloilo",           # Region VI
    "Cebu",             # Region VII
    "Eastern Samar",    # Region VIII
    "Basilan",          # Autonomous region in Muslim Mindanao
    "Lanao del Norte",  # Region X
    "Davao del Sur",    # Region XI
]
EXPECTED_MONTHS = 74           # May 2020 - Jun 2026
FIRST_MONTH = "2020-05"
LAST_MONTH = "2026-06"
EXPECTED_ROWS = len(SELECTED_MARKETS) * EXPECTED_MONTHS  # 740

# Columns kept in tomato_clean.csv, in this order (same as coconut_clean.csv, D03).
# Every other raw column is removed in clean().
KEEP_COLUMNS = [
    "date", "admin1", "admin2", "market", "latitude", "longitude", "price",
]

# Columns that describe the same place (D05): must map 1:1 to market
REGION_ID_COLUMNS = ["admin1", "admin2"]
COORDINATE_COLUMNS = ["latitude", "longitude"]

# Columns that must never be in the clean file (target leakage)
DROP_COLUMNS = ["usdprice"]

# Columns used for sorting
SORT_COLUMNS = ["market", "date"]

# Modelling settings (used from Phase 3 onward)
RANDOM_STATE = 42
N_SPLITS = 5  # TimeSeriesSplit folds, training set only
# PROVISIONAL (team plan). Final split is decided at the Nov 7 gate (D09).
TEST_START = "2025-07-01"

# Plots
DPI = 150


def ensure_dirs():
    """Create the output folders if they do not exist yet."""

    for folder in (
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        FIGURES_DIR,
        TABLES_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)