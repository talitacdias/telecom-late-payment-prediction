"""Feature lists and preprocessing transformers.

Transformers follow the scikit-learn API (fit/transform): parameters such as
quantiles and dropped columns are learned ONLY on training data and then
applied to the test data, which prevents leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import ID_COL, SNAPSHOT_COL, TARGET

CATEGORICAL = ["plan", "region", "acquisition_channel"]

GROUPS = {
    "Profile": ["tenure_months", "autopay", "paperless_billing", "months_of_history"],
    "Billing": ["bill_avg_3m", "bill_avg_6m", "bill_avg_12m", "bill_max_12m",
                "bill_cv_12m", "bill_trend_3_12"],
    "Usage": ["data_gb_avg_3m", "data_gb_avg_6m", "data_gb_avg_12m",
              "data_trend_3_12", "voice_min_avg_3m", "voice_min_avg_12m"],
    "Payment": ["late_count_3m", "late_count_6m", "late_count_12m", "days_late_max_6m",
                "days_late_max_12m", "days_late_avg_12m", "severe_late_count_12m", "open_bills",
                "pct_on_time_12m",
                "months_since_last_late"],
    # support_calls_6m and support_calls_12m exist in the table but are kept OUT of
    # the model: alongside support_calls_3m, logistic regression gave the 12-month
    # volume a negative sign (the real effect is "called more than usual lately")
    # and the customer-level explanation made no sense. Measured cost: -0.001 AUC.
    "Support": ["support_calls_3m"],
}
NUMERIC = [c for cols in GROUPS.values() for c in cols]


def model_columns(df: pd.DataFrame) -> list[str]:
    """Explanatory variables (excludes target, identifier and snapshot)."""
    return [c for c in df.columns if c not in (TARGET, ID_COL, SNAPSHOT_COL)]


class Winsorizer(BaseEstimator, TransformerMixin):
    """Caps extreme values at quantiles learned on the training data."""

    def __init__(self, lower: float = 0.005, upper: float = 0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.lower_bounds_ = X.quantile(self.lower)
        self.upper_bounds_ = X.quantile(self.upper)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        return X.clip(self.lower_bounds_, self.upper_bounds_, axis=1)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class DropRedundant(BaseEstimator, TransformerMixin):
    """Removes redundant variables: of each pair with |correlation| > threshold, keeps one.

    Which one? The one most related to the target. Variables are ranked by
    |correlation with y| and visited from strongest to weakest; a variable is
    kept only if it is not too similar to any variable already kept.

    Why does this matter for logistic regression? With near-identical
    variables (e.g. late payments in 6 and in 12 months) the model splits the
    effect between them unstably and may even flip the sign of one - and the
    customer explanation becomes nonsense ("having ZERO late payments raises
    your risk").
    """

    def __init__(self, threshold: float = 0.75):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        corr = X.corr().abs()
        if y is not None:
            strength = X.corrwith(pd.Series(np.asarray(y), index=X.index)).abs().fillna(0)
            order = strength.sort_values(ascending=False).index
        else:
            order = X.columns
        self.kept_ = []
        for c in order:
            if all(corr.loc[c, k] <= self.threshold for k in self.kept_):
                self.kept_.append(c)
        self.kept_ = [c for c in X.columns if c in self.kept_]  # keep the original order
        self.dropped_ = [c for c in X.columns if c not in self.kept_]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        return X[self.kept_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.kept_, dtype=object)
