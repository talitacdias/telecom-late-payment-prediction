"""Turning the model into money: how much COULD acting before the delay be worth?

IMPORTANT - every $ value in this module is an ESTIMATE, not a measured
result. It depends on assumptions (in ``config.py``, all fictitious):

    ACTION_COST         cost of the preventive action per contacted customer
    ACTION_EFFICACY     share of severe late payments the action avoids  <- the most uncertain
    COLLECTION_COST     collections cost when a > 30-day delay happens
    LOSS_SHARE_OF_BILL  share of the bill that becomes a loss

Even when we use the true target of the test period (who actually paid late),
the effect of the action was never observed: nobody was contacted in the data.
The real gain can only be measured with an experiment (A/B test).

For each customer, the expected value of contacting them is:

    expected_gain = P(late) x efficacy x loss_if_late - action_cost

Rule: contact customers with expected_gain > 0. This only works if P(late) is
a real probability - which is why the model must be CALIBRATED.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ACTION_COST, ACTION_EFFICACY, COLLECTION_COST, LOSS_SHARE_OF_BILL

ESTIMATE_NOTE = ("Estimate based on fictitious assumptions: $6 action per customer, 30% efficacy, "
                 "loss = $45 + bill amount. Not a measured result.")


def loss_if_late(X: pd.DataFrame) -> np.ndarray:
    """Estimated $ lost if the customer pays > 30 days late: collections + part of the next bill.

    The next bill is estimated by the average of the last 3 months.
    """
    return COLLECTION_COST + LOSS_SHARE_OF_BILL * X["bill_avg_3m"].to_numpy()


def expected_gain(prob: np.ndarray, loss: np.ndarray, efficacy: float | None = None) -> np.ndarray:
    """Expected value ($, estimated) of contacting each customer."""
    efficacy = ACTION_EFFICACY if efficacy is None else efficacy
    return prob * efficacy * loss - ACTION_COST


def policy_outcome(y, contact, loss, efficacy: float | None = None) -> dict:
    """ESTIMATED outcome of a contact policy.

    Uses the true target of the period (who actually paid late) to count late
    payers reached - that is observed. Late payments avoided and the gain
    depend on the assumed efficacy of the action - that is an assumption.
    """
    efficacy = ACTION_EFFICACY if efficacy is None else efficacy
    y, contact = np.asarray(y).astype(bool), np.asarray(contact).astype(bool)
    contacted = int(contact.sum())
    loss_avoided = float((loss * (y & contact)).sum() * efficacy)
    cost = contacted * ACTION_COST
    return {
        "customers contacted": contacted,
        "% of base": contacted / len(y),
        "late payers reached": int((y & contact).sum()),
        "% of late payers reached": (y & contact).sum() / max(y.sum(), 1),
        "late payments avoided (estimated)": (y & contact).sum() * efficacy,
        "estimated loss avoided ($)": loss_avoided,
        "action cost ($)": cost,
        "estimated net gain ($)": loss_avoided - cost,
    }


def compare_policies(y, prob, loss) -> pd.DataFrame:
    """Compare: do nothing, contact everyone, the model's rule and top-k% by score."""
    n = len(y)
    order = np.argsort(-prob)
    policies = {
        "Contact nobody": np.zeros(n, bool),
        "Contact everyone": np.ones(n, bool),
        "Model: expected gain > 0": expected_gain(prob, loss) > 0,
    }
    for pct in (0.05, 0.10, 0.20, 0.30):
        m = np.zeros(n, bool)
        m[order[: int(round(pct * n))]] = True
        policies[f"Model: top {pct:.0%} by score"] = m
    return pd.DataFrame({name: policy_outcome(y, m, loss) for name, m in policies.items()}).T


def gain_curve(y, sort_by, loss, steps: int = 50) -> pd.DataFrame:
    """ESTIMATED net gain when contacting customers in decreasing order of `sort_by`.

    Use the expected gain as ordering: it is the same order as the contact rule.
    """
    order = np.argsort(-np.asarray(sort_by))
    y_ord = np.asarray(y)[order].astype(float)
    gain_ord = y_ord * ACTION_EFFICACY * np.asarray(loss)[order] - ACTION_COST
    cumulative = np.concatenate([[0.0], np.cumsum(gain_ord)])
    idx = np.unique(np.linspace(0, len(y_ord), steps + 1).astype(int))
    return pd.DataFrame({"% contacted": idx / len(y_ord), "estimated net gain ($)": cumulative[idx]})
