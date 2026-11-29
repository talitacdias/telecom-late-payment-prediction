"""Feature engineering in pandas (reference implementation).

Turns the monthly history (1 row per customer x month) into a modeling table
with 1 row per customer x SNAPSHOT.

What is a snapshot?
    A "picture" of the customer base at the end of a month. ``snapshot_date``
    is the month; the CUTOFF DATE is the last day of that month. For each
    snapshot:

    * features use ONLY what was known on the cutoff date;
    * the target looks at the bill of the FOLLOWING month.

        ... Nov  Dec/2025 (cutoff Dec 31) | Jan/2026
        └── features ──────────────────┘   └─ target: more than 30 days late?

Point-in-time correctness - the most important care taken here:
    The raw table stores the date each bill WAS paid. That includes payments
    made AFTER the cutoff date. If we used the final delay directly, the
    December snapshot would "know" that the November bill ends up 45 days
    late, something nobody knew on Dec 31. So for each bill we compute the
    delay OBSERVED up to the cutoff:

        - bill not yet due at the cutoff  -> no payment information;
        - due and paid by the cutoff      -> actual delay (payment - due date);
        - due and NOT paid by the cutoff  -> "open", delay = cutoff - due date
                                             (the final delay is still unknown).

    An EMPTY payment date = a bill still unpaid when the data was extracted.
    It is treated as "unpaid" at any cutoff (open, if already due) and, in the
    target, as more than 30 days late: since we only use snapshots whose target
    has matured, a bill with no payment yet is already past 30 days.

    Since the bill for month m is due on the 10th of month m+1, the bill of
    the snapshot month itself is never due at the cutoff. PAYMENT windows look
    at the last k bills that are DUE (months 1..k before the snapshot);
    BILLING and USAGE windows look at the last k months (0..k-1).

The same logic lives in ``feature_engineering_spark.py`` (PySpark). The test
``test_pandas_pyspark_parity`` guarantees both produce the same values.

Features:
    billing/usage (3, 6, 12-month windows): bill_avg_{k}m, data_gb_avg_{k}m,
        support_calls_{k}m, voice_min_avg_3m, voice_min_avg_12m, bill_max_12m,
        bill_cv_12m, bill_trend_3_12, data_trend_3_12
    payment (last bills due): late_count_{k}m, days_late_max_6m,
        days_late_max_12m, days_late_avg_12m, severe_late_count_12m,
        open_bills, pct_on_time_12m, months_since_last_late
    profile: months_of_history, tenure_months
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (BILLS_CSV, CUSTOMERS_CSV, ID_COL, MODELING_TABLE, SNAPSHOT_COL, TARGET,
                     TEST_SNAPSHOT, TRAIN_SNAPSHOTS, WINDOWS)

LONGEST_WINDOW = max(WINDOWS)
NEVER_LATE = LONGEST_WINDOW + 1  # months_since_last_late when none of the last 12 due bills was late


def default_snapshots() -> list[str]:
    """Every monthly snapshot, from the first training one to the test one."""
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(TRAIN_SNAPSHOTS[0], TEST_SNAPSHOT, freq="MS")]


def cutoff_date(snapshot: str) -> pd.Timestamp:
    """Last day of the snapshot month."""
    return pd.Timestamp(snapshot) + pd.offsets.MonthEnd(0)


def _months_between(end: pd.Timestamp, start: pd.Series) -> pd.Series:
    """Number of months from `start` to `end` (e.g. Dec -> Dec = 0, Nov -> Dec = 1)."""
    start = pd.to_datetime(start)
    return (end.year - start.dt.year) * 12 + (end.month - start.dt.month)


def observed_payment(bills: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Payment status of each bill AS IT WAS KNOWN on the cutoff date.

    Added columns:
        is_due             -> was the bill already due at the cutoff?
        is_open            -> due and still unpaid at the cutoff
        days_late_observed -> days late known at the cutoff (NaN if not due)
    """
    due = pd.to_datetime(bills["due_date"])
    paid = pd.to_datetime(bills["payment_date"])  # empty = not paid yet
    is_due = due <= cutoff
    unpaid_at_cutoff = paid.isna() | (paid > cutoff)  # anything after the cutoff has not happened yet
    paid_by = paid.where(~unpaid_at_cutoff, cutoff)
    days = (paid_by - due).dt.days.clip(lower=0)
    return bills.assign(is_due=is_due, is_open=is_due & unpaid_at_cutoff,
                        days_late_observed=days.where(is_due))


def _features_for_snapshot(bills: pd.DataFrame, snapshot: str) -> pd.DataFrame:
    ref, cutoff = pd.Timestamp(snapshot), cutoff_date(snapshot)
    b = bills.assign(months_ago=_months_between(ref, bills["billing_month"]))
    b = b[(b["months_ago"] >= 0) & (b["months_ago"] <= LONGEST_WINDOW)]
    b = observed_payment(b, cutoff)
    b["was_late"] = (b["days_late_observed"] > 0).astype(int)
    b["severe_late"] = (b["days_late_observed"] > 30).astype(int)

    # "Masked" columns: the value only counts inside the window (equivalent to Spark's F.when).
    # Billing and usage: months 0..k-1.  Payment: last k bills that are due (months 1..k).
    for k in WINDOWS:
        usage = b["months_ago"] < k
        payment = b["is_due"] & (b["months_ago"] <= k)
        b[f"bill_{k}"] = b["bill_amount"].where(usage)
        b[f"data_{k}"] = b["data_usage_gb"].where(usage)
        b[f"calls_{k}"] = b["support_calls"].where(usage, 0)
        b[f"voice_{k}"] = b["voice_minutes"].where(usage)
        b[f"late_{k}"] = b["was_late"].where(payment, 0)
        b[f"days_{k}"] = b["days_late_observed"].where(payment)
    b["history"] = (b["months_ago"] < LONGEST_WINDOW).astype(int)
    b["due_12"] = b["is_due"].astype(int)
    b["open"] = b["is_open"].astype(int)
    b["severe"] = b["severe_late"].where(b["is_due"], 0)
    b["late_month"] = b["months_ago"].where(b["was_late"] == 1)

    agg = {"months_of_history": ("history", "sum"), "bills_due_12m": ("due_12", "sum")}
    for k in WINDOWS:
        agg[f"bill_avg_{k}m"] = (f"bill_{k}", "mean")
        agg[f"data_gb_avg_{k}m"] = (f"data_{k}", "mean")
        agg[f"late_count_{k}m"] = (f"late_{k}", "sum")
        agg[f"support_calls_{k}m"] = (f"calls_{k}", "sum")
    agg |= {
        "voice_min_avg_3m": ("voice_3", "mean"),
        "voice_min_avg_12m": ("voice_12", "mean"),
        "bill_max_12m": ("bill_12", "max"),
        "bill_std_12m": ("bill_12", "std"),
        "days_late_max_6m": ("days_6", "max"),
        "days_late_max_12m": ("days_12", "max"),
        "days_late_avg_12m": ("days_12", "mean"),
        "severe_late_count_12m": ("severe", "sum"),
        "open_bills": ("open", "sum"),
        "months_since_last_late": ("late_month", "min"),
        "_active": ("months_ago", lambda s: (s == 0).any()),
    }
    f = b.groupby(ID_COL).agg(**agg)
    f = f[f.pop("_active")]  # only customers with a bill in the snapshot month

    f["bill_cv_12m"] = f.pop("bill_std_12m") / f["bill_avg_12m"]
    f["pct_on_time_12m"] = 1 - f["late_count_12m"] / f["bills_due_12m"].replace(0, np.nan)
    f = f.drop(columns="bills_due_12m")
    f["months_since_last_late"] = f["months_since_last_late"].fillna(NEVER_LATE)
    f["bill_trend_3_12"] = f["bill_avg_3m"] / f["bill_avg_12m"]
    f["data_trend_3_12"] = f["data_gb_avg_3m"] / f["data_gb_avg_12m"]

    # Target: was the FOLLOWING month's bill paid more than 30 days late?
    # (the FINAL delay - which is why a snapshot's target only "matures" ~30 days after the due date)
    next_month = bills[_months_between(ref, bills["billing_month"]) == -1]
    paid = pd.to_datetime(next_month["payment_date"])
    final_delay = (paid - pd.to_datetime(next_month["due_date"])).dt.days
    severe = paid.isna() | (final_delay > 30)  # no payment = more than 30 days late (see docstring)
    target = pd.Series(severe.astype(int).to_numpy(), index=next_month[ID_COL], name=TARGET)

    f = f.join(target, how="left")
    return f.reset_index().assign(**{SNAPSHOT_COL: snapshot})


def build_features(bills: pd.DataFrame, customers: pd.DataFrame,
                   snapshots: list[str] | None = None) -> pd.DataFrame:
    """Modeling table stacking the requested snapshots (default: all)."""
    snapshots = snapshots or default_snapshots()
    table = pd.concat([_features_for_snapshot(bills, s) for s in snapshots], ignore_index=True)
    table = customers.merge(table, on=ID_COL, how="inner")

    # Tenure at the snapshot date (the signup month counts as 1)
    ref, signup = pd.to_datetime(table[SNAPSHOT_COL]), pd.to_datetime(table["signup_date"])
    table["tenure_months"] = (ref.dt.year - signup.dt.year) * 12 + (ref.dt.month - signup.dt.month) + 1
    table = table.drop(columns="signup_date")

    table = table.replace([np.inf, -np.inf], np.nan)
    num = table.select_dtypes("number").columns.drop([ID_COL, TARGET])
    table[num] = table[num].astype(float).round(4)
    cols = [SNAPSHOT_COL, ID_COL] + [c for c in table.columns if c not in (SNAPSHOT_COL, ID_COL)]
    return table[cols].sort_values([SNAPSHOT_COL, ID_COL]).reset_index(drop=True)


def main():
    bills = pd.read_csv(BILLS_CSV)
    customers = pd.read_csv(CUSTOMERS_CSV)
    table = build_features(bills, customers)
    MODELING_TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(MODELING_TABLE, index=False)
    print(f"Modeling table: {table.shape[0]:,} rows (customer x snapshot), "
          f"{table[SNAPSHOT_COL].nunique()} snapshots -> {MODELING_TABLE}")


if __name__ == "__main__":
    main()
