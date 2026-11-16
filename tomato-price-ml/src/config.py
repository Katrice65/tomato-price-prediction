"""Single source of truth for project paths, columns and dataset settings.

Names used by the Phase 1 code come first; short aliases at the end keep the
teammates' files (features.py, lr_model.py, rf_model.py, evaluate.py) importable.
"""

from datetime import date, timedelta
from pathlib import Path

# ---- Project directory -------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---- Data directories --------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# ---- Dataset paths -----------------------------------------------------------
RAW_DATA_PATH = RAW_DATA_DIR / "tomato_retail_price_2020_2026.csv"
CLEAN_DATA_PATH = INTERIM_DATA_DIR / "tomato_clean.csv"
FEATURES_DATA_PATH = PROCESSED_DATA_DIR / "tomato_features.csv"

STORM_FILE = RAW_DATA_DIR / "ibtracs_philippines_unique_storms_2020_2026.csv"

USE_TYPHOON = True

TYPHOON_FEATURES = [
    "storm_lag1",
    "storm_lag2",
    "storm_roll3",
]
# ---- Output directories ------------------------------------------------------
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

# ---- Dataset columns ---------------------------------------------------------
DATE_COLUMN = "date"
TARGET_COLUMN = "price"
MARKET_COLUMN = "market"

# Columns kept in tomato_clean.csv, in this order (same as coconut_clean.csv, D03).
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

# ---- Markets (D02): one per region, each with all 74 months -------------------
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
EXPECTED_MARKETS = len(SELECTED_MARKETS)                # 10
EXPECTED_MONTHS = 74                                    # May 2020 - Jun 2026
EXPECTED_ROWS = EXPECTED_MARKETS * EXPECTED_MONTHS      # 740
FIRST_MONTH = "2020-05"
LAST_MONTH = "2026-06"

# ---- Modelling settings (used from Phase 3 onward) ------------------------------
RANDOM_STATE = 42
# Legacy setting: used only by models.tune() (GridSearchCV with TimeSeriesSplit).
# The reported results do NOT use it. Settings in the paper are chosen on the two
# expanding-window validation folds from split.validation_folds().
N_SPLITS = 5

# PROVISIONAL (team plan). Final split is decided at the Nov 7 gate (D09).
TEST_START = "2025-07-01"
TEST_END = "2026-06-30"
# Last day of training = the day before the test period starts
TRAIN_END = (date.fromisoformat(TEST_START) - timedelta(days=1)).isoformat()

# ---- Feature table format (Phase 3; updated to the Phase 3 plan, D15) ------------
BASE_MONTH = FIRST_MONTH       # t_index = months since this month
LAG_DROP_MONTHS = 3            # price_lag3 drops each market's first 3 months
                               # (becomes 12 only if price_lag12 is added)

# market is the ONLY region column (admin1/admin2 are duplicates of it, D05).
CATEGORICAL_FEATURES = ["market"]          # one-hot inside the Pipeline

# Time features (Member A, D15). Set A and Set B are compared in Phase 4 on
# validation data only; the winner is logged then. Until then Set A is the
# provisional default in NUMERIC_FEATURES.
TIME_FEATURES_A = ["year", "month", "month_sin", "month_cos", "t_index"]
TIME_FEATURES_B = ["month_sin", "month_cos", "t_index"]   # no year / month

# Lag features per market (Member C): previous months only, never the current price
LAG_FEATURES = [
    "price_lag1", "price_lag2", "price_lag3",
    "price_roll3_mean", "dev_roll3", "momentum",
]

# National features (Member B, D14). gap_national = price_lag1 - national_lag1.
# The 8 lag and cross-market columns (LAG_FEATURES + NATIONAL_FEATURES) are exact
# linear combinations of price_lag1, price_lag2, price_lag3 and national_lag1
# (rank 4 of 8, checked on the training rows). The models still fit, but individual
# Linear Regression coefficients are not interpretable (see D24).
NATIONAL_FEATURES = ["national_lag1", "gap_national"]

# latitude / longitude are NOT numeric model features here: they repeat the
# market one-hot (D05, D13). They stay in the table for models without it.
NUMERIC_FEATURES = TIME_FEATURES_A + LAG_FEATURES + NATIONAL_FEATURES
FEATURES = (
    CATEGORICAL_FEATURES
    + NUMERIC_FEATURES
    + (TYPHOON_FEATURES if USE_TYPHOON else [])
)

OUTPUT_COLUMNS = (
    ["date", "market", "latitude", "longitude", "price"]
    + TIME_FEATURES_A
    + LAG_FEATURES
    + NATIONAL_FEATURES
    + (TYPHOON_FEATURES if USE_TYPHOON else [])
)

# Expected sizes of the features file, derived so they cannot drift (710 / 590 / 120)
EXPECTED_FEATURE_ROWS = EXPECTED_MARKETS * (EXPECTED_MONTHS - LAG_DROP_MONTHS)
EXPECTED_TEST_ROWS = EXPECTED_MARKETS * 12
EXPECTED_TRAIN_ROWS = EXPECTED_FEATURE_ROWS - EXPECTED_TEST_ROWS

# ---- Plots -------------------------------------------------------------------
DPI = 150

# ---- Aliases (names used in the team plan and in teammates' files) ----------------
ROOT = _ROOT = PROJECT_ROOT
RAW = RAW_FILE = RAW_PATH = RAW_DATA_PATH
INTERIM = INTERIM_FILE = CLEAN_PATH = CLEAN_DATA_PATH
PROCESSED = PROCESSED_FILE = FEATURES_DATA_PATH
MODELS = MODELS_DIR
FIGURES = FIG_DIR = FIGURES_DIR
TABLES = TABLE_DIR = TABLES_DIR
TARGET = TARGET_COL = TARGET_COLUMN
KEEP_COLS = USABLE_COLUMNS = KEEP_COLUMNS
LEAKAGE_COLUMNS = DROP_COLUMNS
REGION_COLUMNS = REGION_ID_COLUMNS
FIG_DPI = DPI
JUNK_PREFIX = "Unnamed"
PREFIX_EDA_A = "a_"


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