"""Batch scoring: what runs every month in production.

Monthly flow:
    1. feature engineering (PySpark) builds the month's snapshot;
    2. this script loads the saved model and scores every customer;
    3. it writes a file for Collections with: probability of being late, risk
       band, whether contacting is worth it (expected gain > 0) and the top 3
       reasons;
    4. it checks the PSI of the score and features against training - if
       something shifted a lot, the script warns.

Usage:
    python -m src.score --snapshot 2025-12-01
    python -m src.score --snapshot 2025-12-01 --output reports/scores_2025-12.csv
"""
from __future__ import annotations

import argparse

import joblib
import pandas as pd

from .business import expected_gain, loss_if_late
from .config import FINAL_MODEL, ID_COL, REPORTS_DIR, SNAPSHOT_COL
from .explain import SubstitutionExplainer
from .features import NUMERIC
from .monitoring import classify_psi, psi, psi_table
from .train import load_modeling_table


def score(snapshot_df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    X = snapshot_df[artifact["columns"]]
    prob = artifact["model"].predict_proba(X)[:, 1]
    gain = expected_gain(prob, loss_if_late(X))

    out = pd.DataFrame({
        ID_COL: snapshot_df[ID_COL],
        SNAPSHOT_COL: snapshot_df[SNAPSHOT_COL],
        "prob_late_30d": prob.round(4),
        # band 10 = top 10% riskiest customers of the snapshot
        "risk_band": pd.qcut(pd.Series(prob).rank(method="first"), 10, labels=range(1, 11)).astype(int),
        "expected_gain_of_action": gain.round(2),
        "contact": gain > 0,
    })
    explainer = SubstitutionExplainer(artifact["model"], artifact["reference"])
    reasons = explainer.top_reasons(X.reset_index(drop=True))
    return pd.concat([out.reset_index(drop=True), reasons], axis=1)


def check_stability(snapshot_df: pd.DataFrame, scored: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    psi_score = psi(artifact["reference_scores"], scored["prob_late_30d"])
    print(f"Score PSI: {psi_score:.3f} ({classify_psi(psi_score)})")
    t = psi_table(artifact["reference"], snapshot_df, NUMERIC)
    alerts = t[t["status"] != "stable"]
    if len(alerts):
        print("Variables outside the training pattern:")
        print(alerts.round(3).to_string())
    else:
        print("All variables stable relative to training.")
    return t


def main(snapshot: str, output: str | None = None):
    artifact = joblib.load(FINAL_MODEL)
    table = load_modeling_table()
    snapshot_df = table[table[SNAPSHOT_COL] == snapshot].reset_index(drop=True)
    if snapshot_df.empty:
        raise SystemExit(f"Snapshot {snapshot} not found in the modeling table.")

    scored = score(snapshot_df, artifact)
    destination = output or REPORTS_DIR / f"scores_{snapshot[:7]}.csv"
    scored.to_csv(destination, index=False)

    contact = scored["contact"]
    print(f"Model: {artifact['name']} | snapshot {snapshot} | {len(scored):,} customers")
    print(f"Customers to contact: {contact.sum():,} ({contact.mean():.1%}) | "
          f"total expected gain (estimate): ${scored.loc[contact, 'expected_gain_of_action'].sum():,.0f}")
    check_stability(snapshot_df, scored, artifact)
    print(f"File for Collections: {destination}")
    return scored


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Score a snapshot with the saved model")
    p.add_argument("--snapshot", required=True, help="snapshot date, e.g. 2025-12-01")
    p.add_argument("--output", help="output CSV path")
    a = p.parse_args()
    main(a.snapshot, a.output)
