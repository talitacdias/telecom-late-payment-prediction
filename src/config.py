"""Central project settings.

Every "magic number" (dates, windows, business assumptions) lives here so it is
easy to find, discuss and change.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CUSTOMERS_CSV = RAW_DIR / "customers.csv"
BILLS_CSV = RAW_DIR / "monthly_bills.csv"
PROCESSED_DIR = DATA_DIR / "processed"
MODELING_TABLE = PROCESSED_DIR / "modeling_table.csv"

REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"
FINAL_MODEL = MODELS_DIR / "final_model.joblib"

# ----------------------------------------------------------------------------
# Columns
# ----------------------------------------------------------------------------
ID_COL = "customer_id"          # identifier; never used as a feature
SNAPSHOT_COL = "snapshot_date"  # monthly snapshot ("vintage") of the portfolio
TARGET = "late_30d"             # 1 = NEXT month's bill paid more than 30 days late

# ----------------------------------------------------------------------------
# Timeline
# ----------------------------------------------------------------------------
# Simulated history runs from Jan/2024 to Jan/2026. Each snapshot is a picture
# of the customer base at the end of a month, with the target observed in the
# following month.
HISTORY_START = "2024-01-01"
HISTORY_END = "2026-01-01"
WINDOWS = [3, 6, 12]  # look-back windows (months) used in feature engineering
DUE_DAY = 10          # the bill for month m is due on the 10th of month m+1

# CUTOFF DATE of a snapshot = last day of the snapshot month. Only what was
# already known on that day goes into the features. Example, Dec/2025 snapshot (cutoff Dec 31):
#   Dec bill -> due Jan 10: not due yet, no payment information;
#   Nov bill -> due Dec 10: if unpaid by Dec 31 it is "open", 21 days late
#               (its final delay is still unknown).

# TIME-BASED split (out-of-time validation):
#   train      -> snapshots Dec/2024 to Aug/2025
#   validation -> Sep/2025 and Oct/2025 (calibration and model selection)
#   OOT test   -> Dec/2025 (target = Jan/2026 bill, due Feb 10)
# The model is trained in mid-Jan/2026. A bill's target ("paid more than 30 days
# late?") is only known on the day after the 30th day past its due date:
#   Oct/2025 snapshot -> Nov bill, due Dec 10 -> target known from Jan 10  (ok)
#   Nov/2025 snapshot -> Dec bill, due Jan 10 -> target known from Feb 10  (not yet)
# The Nov/2025 snapshot is left out - using it would mean peeking into the future.
#
# Why is the target the FOLLOWING month's bill (Jan) and not the Dec bill, which
# is due first? See docs/decisions.md, D2: it gives ~6 weeks for the preventive action.
TRAIN_SNAPSHOTS = ("2024-12-01", "2025-08-01")
VALIDATION_SNAPSHOTS = ("2025-09-01", "2025-10-01")
TEST_SNAPSHOT = "2025-12-01"

RANDOM_STATE = 42
CV_FOLDS = 3

# ----------------------------------------------------------------------------
# Business assumptions (FICTITIOUS - in a real project they come from Collections)
# ----------------------------------------------------------------------------
ACTION_COST = 6.0          # $ per contacted customer (SMS + call + autopay offer)
ACTION_EFFICACY = 0.30     # share of severe late payments the preventive action avoids
COLLECTION_COST = 45.0     # $ spent on collections when a > 30-day delay happens
# SIMPLIFICATION: assumes the whole bill becomes a loss once the delay passes 30
# days. In practice many of these bills are paid later; the real value (expected
# loss on the balance) would come from the credit team. See docs/decisions.md, D15.
LOSS_SHARE_OF_BILL = 1.0

# ----------------------------------------------------------------------------
# Visuals
# ----------------------------------------------------------------------------
# Palette (blue / orange / teal) with colorblind-validated separation
COLORS = ["#257de0", "#f47230", "#00b894"]
CLASS_COLOR = {0: COLORS[0], 1: COLORS[1]}
