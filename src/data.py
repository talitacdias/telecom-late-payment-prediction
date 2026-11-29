"""Raw data simulation for a FICTITIOUS telecom operator.

Two tables are generated, in the shape they would come from a data lake:

* ``customers.csv``     - customer master data: 1 row per customer.
* ``monthly_bills.csv`` - history: 1 row per customer x month, Jan/2024 to
  Jan/2026, with bill amount, usage, support calls, DUE DATE and PAYMENT DATE.

Why dates rather than "days late"? Because how late a bill ends up is only
known over time: on the due date nobody knows whether it will be 45 days
late. Storing dates lets feature engineering rebuild what was known at each
cutoff date (see ``feature_engineering.py``).

Note also there is NO ready-made target column: the target is built from the
bills themselves (more than 30 days late on the following month's bill). That
is how it works in real projects - the label has to be derived from history.

How behaviour is generated (summary):
1. Each customer has fixed traits: financial fragility, plan, autopay, usage
   profile and propensity to call support.
2. Month by month, a customer may enter a period of "financial stress"
   (lasting a few months). Under stress they pay late more often, call support
   more and cut data usage.
3. Paying late last month makes paying late again more likely (inertia).
4. From Oct/2025 on there is a mild economic downturn for everybody - a change
   of scenario (drift) that monitoring has to catch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BILLS_CSV, CUSTOMERS_CSV, DUE_DAY, HISTORY_END, HISTORY_START, ID_COL

# plan -> (base bill amount in $, effect on late-payment risk)
PLANS = {"Basic": (65, 0.55), "Individual": (110, 0.0), "Family": (210, -0.35)}
REGIONS = ["East", "South", "North", "Central", "West"]
CHANNELS = ["Store", "Online", "Telesales", "Reseller"]
DOWNTURN_START = "2025-10-01"


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def simulate_raw_data(n: int = 12_000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (customers, bills). Same seed -> same data."""
    rng = np.random.default_rng(seed)
    months = pd.date_range(HISTORY_START, HISTORY_END, freq="MS")
    T = len(months)

    # ------------------------------------------------------------------
    # 1. Customer master data (fixed traits)
    # ------------------------------------------------------------------
    ids = rng.choice(np.arange(1_000_000, 9_999_999), size=n, replace=False)
    plan = rng.choice(list(PLANS), size=n, p=[0.45, 0.35, 0.20])
    region = rng.choice(REGIONS, size=n, p=[0.42, 0.15, 0.25, 0.10, 0.08])
    channel = rng.choice(CHANNELS, size=n, p=[0.35, 0.30, 0.20, 0.15])
    autopay = (rng.random(n) < 0.35).astype(int)
    paperless = (rng.random(n) < np.where(channel == "Online", 0.85, 0.55)).astype(int)

    # 75% were already customers before 2024; 25% join during the period
    existing = rng.random(n) < 0.75
    months_before_2024 = np.clip(rng.gamma(1.6, 18, n), 1, 150).round().astype(int)
    join_month = np.where(existing, -months_before_2024, rng.integers(1, T - 2, n))  # calendar index
    signup_date = [(months[0] + pd.DateOffset(months=int(m))).strftime("%Y-%m-%d") for m in join_month]

    # latent traits (not directly observed by the model)
    fragility = rng.normal(0, 1, n)
    plan_effect = np.array([PLANS[p][1] for p in plan])
    base_bill = np.array([PLANS[p][0] for p in plan]) * rng.lognormal(0, 0.25, n)
    data_usage = rng.gamma(3, 4, n)
    voice_usage = rng.gamma(2, 120, n)
    support_propensity = rng.gamma(1.2, 0.25, n)

    # ------------------------------------------------------------------
    # 2. Monthly history
    # ------------------------------------------------------------------
    stressed = np.zeros(n, dtype=bool)
    late_before = np.zeros(n, dtype=bool)
    downturn = months >= pd.Timestamp(DOWNTURN_START)
    tables = []
    for t, month in enumerate(months):
        active = join_month <= t
        tenure = np.maximum(t - join_month, 0) + 1

        # enter / leave financial stress (fragile customers enter more; lasts ~4 months)
        enters = rng.random(n) < 0.025 * np.exp(0.5 * fragility)
        leaves = rng.random(n) < 0.25
        stressed = np.where(stressed, ~leaves, enters)

        risk = (-1.9 + 0.85 * fragility + plan_effect - 0.9 * autopay
                - 0.2 * np.log(tenure) + 1.5 * stressed + 0.7 * late_before
                + 0.35 * downturn[t])
        late = rng.random(n) < _sigmoid(risk)
        days_scale = 13 + 16 * stressed + 6 * (fragility > 1)
        days = np.where(late, np.clip(rng.gamma(1.6, days_scale), 1, 120), 0).round()

        data = rng.gamma(4, data_usage / 4) * np.where(stressed, 0.7, 1.0)
        amount = base_bill * rng.lognormal(0, 0.08, n) + 0.9 * np.maximum(data - 10, 0)
        calls = rng.poisson(support_propensity + 0.6 * stressed + 0.3 * late)

        # The bill for month m is due on day DUE_DAY of month m+1.
        # Customers who pay on time usually pay up to 9 days before the due date.
        due = month + pd.DateOffset(months=1, days=DUE_DAY - 1)
        early = np.where(days == 0, rng.integers(0, 10, n), 0)
        paid = due + pd.to_timedelta(days - early, unit="D")

        tables.append(pd.DataFrame({
            ID_COL: ids[active],
            "billing_month": month.strftime("%Y-%m-%d"),
            "bill_amount": amount[active].round(2),
            "data_usage_gb": data[active].round(2),
            "voice_minutes": rng.poisson(voice_usage)[active],
            "support_calls": calls[active],
            "due_date": due.strftime("%Y-%m-%d"),
            "payment_date": paid[active].strftime("%Y-%m-%d"),
        }))
        late_before = late

    bills = pd.concat(tables, ignore_index=True)

    # metering failure: ~3% of customers with no data usage recorded
    no_metering = np.isin(bills[ID_COL], ids[rng.random(n) < 0.03])
    bills.loc[no_metering, "data_usage_gb"] = np.nan

    customers = pd.DataFrame({
        ID_COL: ids, "signup_date": signup_date, "plan": plan, "region": region,
        "acquisition_channel": channel, "autopay": autopay, "paperless_billing": paperless,
    })
    customers.loc[rng.random(n) < 0.01, "acquisition_channel"] = np.nan  # incomplete records
    return customers, bills.sort_values([ID_COL, "billing_month"]).reset_index(drop=True)


def save_raw_data(**kwargs) -> None:
    customers, bills = simulate_raw_data(**kwargs)
    CUSTOMERS_CSV.parent.mkdir(parents=True, exist_ok=True)
    customers.to_csv(CUSTOMERS_CSV, index=False)
    bills.to_csv(BILLS_CSV, index=False)
    days = (pd.to_datetime(bills["payment_date"]) - pd.to_datetime(bills["due_date"])).dt.days
    severe = (days > 30).mean()
    print(f"customers:     {len(customers):>9,} rows -> {CUSTOMERS_CSV}")
    print(f"monthly_bills: {len(bills):>9,} rows -> {BILLS_CSV}")
    print(f"bills more than 30 days late: {severe:.1%}")


if __name__ == "__main__":
    save_raw_data()
