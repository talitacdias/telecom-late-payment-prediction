"""Model monitoring in production.

Once the model is live, the world changes: the economy worsens, a new plan is
launched, the collections system changes. We monitor two things:

1. STABILITY (no target needed, can be measured on scoring day):
   PSI compares the distribution of a variable (or of the score) in the
   current snapshot against its distribution in training.

       PSI = sum (actual_i - expected_i) x ln(actual_i / expected_i)

   Common rule of thumb:
       PSI < 0.10  -> stable
       0.10 - 0.25 -> watch
       PSI > 0.25  -> significant shift: investigate / consider retraining

2. PERFORMANCE (needs the target, which only arrives ~30 days later):
   AUC and actual x predicted rate per snapshot.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import SNAPSHOT_COL, TARGET


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index with bins defined by the quantiles of `expected`."""
    expected = pd.Series(expected).dropna().to_numpy(dtype=float)
    actual = pd.Series(actual).dropna().to_numpy(dtype=float)
    cuts = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(cuts) < 3:  # near-constant variable: compare value by value
        values = np.union1d(np.unique(expected), np.unique(actual))
        e = np.array([(expected == v).mean() for v in values])
        a = np.array([(actual == v).mean() for v in values])
    else:
        cuts[0], cuts[-1] = -np.inf, np.inf
        e = np.histogram(expected, cuts)[0] / len(expected)
        a = np.histogram(actual, cuts)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def classify_psi(value: float) -> str:
    return "stable" if value < 0.10 else ("watch" if value < 0.25 else "ALERT")


def psi_table(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """PSI of each numeric column between the reference (train) and current data."""
    rows = [{"variable": c, "PSI": psi(reference[c], current[c])} for c in columns]
    t = pd.DataFrame(rows).sort_values("PSI", ascending=False).set_index("variable")
    t["status"] = t["PSI"].map(classify_psi)
    return t


def performance_by_snapshot(table: pd.DataFrame, prob: np.ndarray) -> pd.DataFrame:
    """AUC, actual rate and predicted rate (mean calibrated score) per snapshot."""
    df = table[[SNAPSHOT_COL, TARGET]].assign(prob=prob)
    return df.groupby(SNAPSHOT_COL).apply(lambda g: pd.Series({
        "customers": len(g),
        "actual rate": g[TARGET].mean(),
        "predicted rate": g["prob"].mean(),
        "ROC AUC": roc_auc_score(g[TARGET], g["prob"]),
    }), include_groups=False)
