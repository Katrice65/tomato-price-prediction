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
FEATURES_DATA_PATH = PROCESSED_DATA_DIR / "tomato_features.csv"

# Output directories
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

# Dataset columns
DATE_COLUMN = "date"
TARGET_COLUMN = "price"
REGION_COLUMN = "market"  # ONE region column only (admin1/admin2/market are 1:1)

# Columns to remove (columns that do not exist in the file are skipped)
# usdprice = price / exchange rate (target leakage)
# market_id = duplicate of market (perfect multicollinearity)
DROP_COLUMNS = ["usdprice", "market_id"]

# Columns kept after cleaning (expected, checked in EDA A)
USABLE_COLUMNS = [
    "date", "admin1", "admin2", "market", "latitude", "longitude", "price",
]

# Columns used for sorting
SORT_COLUMNS = ["market", "date"]

# Split and modelling (used from Phase 3 onward)
RANDOM_STATE = 42
TEST_START = "2025-07-01"  # proposed; confirm at the Nov 7 meeting
N_SPLITS = 5               # TimeSeriesSplit folds, training set only
LAGS = [1, 3]              # add 12 only if EDA C supports it
ROLL_WINDOW = 3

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