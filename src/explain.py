"""Customer-level explanation: WHY did this customer get this score?

Collections does not act on a number alone: the agent needs to know what drove
it ("late 3 times this year", "no autopay"). We use a SUBSTITUTION
explanation, which works with any model:

    effect_j = P(late | customer) - P(late | customer with variable j
                                     replaced by the typical value of the base)

* positive effect -> this variable's value RAISES the customer's risk;
* negative effect -> it LOWERS the risk.

"Typical value" = median (numeric) or most frequent category (categorical) in
training. Effects are reported in percentage points (pp) of probability, a
unit the business understands.

Limitation (worth knowing): we replace ONE variable at a time. When two
variables move together (e.g. late payments in 3 and in 12 months), each one
shows only the part of the effect the other does not explain. Methods such as
SHAP (the `shap` library) split that joint effect more fairly - the natural
next step if the project goes to production.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import CATEGORICAL


class SubstitutionExplainer:
    def __init__(self, model, X_reference: pd.DataFrame):
        self.model = model
        self.columns = list(X_reference.columns)
        self.typical = {c: (X_reference[c].mode(dropna=True).iloc[0] if c in CATEGORICAL
                            else X_reference[c].median()) for c in self.columns}

    def _prob(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.columns])[:, 1]

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Effect (in percentage points) of each variable, one row per customer."""
        base = self._prob(X)
        effects = {}
        for c in self.columns:
            X_swapped = X.copy()
            X_swapped[c] = self.typical[c]
            effects[c] = (base - self._prob(X_swapped)) * 100
        return pd.DataFrame(effects, index=X.index)

    def top_reasons(self, X: pd.DataFrame, n: int = 3, min_pp: float = 0.1) -> pd.DataFrame:
        """The `n` variables that most RAISE each customer's risk, as text.

        Effects smaller than `min_pp` are ignored (not worth mentioning).
        """
        contrib = self.contributions(X)
        rows = []
        for i, effect in contrib.iterrows():
            top = effect[effect >= min_pp].nlargest(n)
            texts = [f"{var} = {_fmt(X.at[i, var])} (+{val:.1f} pp)" for var, val in top.items()]
            rows.append({f"reason_{k + 1}": (texts[k] if k < len(texts) else "") for k in range(n)})
        return pd.DataFrame(rows, index=X.index)


def _fmt(value) -> str:
    if isinstance(value, (float, np.floating)):
        return "missing" if np.isnan(value) else f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value)
