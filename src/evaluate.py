"""Evaluation metrics and charts."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .config import COLORS

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def style():
    """One consistent style for every chart in the project."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "axes.prop_cycle": plt.cycler(color=COLORS),
    })


def ks(y, proba) -> float:
    """KS statistic: largest gap between the cumulative distributions of goods and bads."""
    fpr, tpr, _ = roc_curve(y, proba)
    return float(np.max(tpr - fpr))


def best_f1_threshold(y, proba) -> float:
    """Cut-off that maximizes F1 (use with out-of-sample probabilities)."""
    prec, rec, thr = precision_recall_curve(y, proba)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])


def metrics(y, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    auc = roc_auc_score(y, proba)
    return {
        "ROC AUC": auc,
        "Gini": 2 * auc - 1,
        "KS": ks(y, proba),
        "PR AUC": average_precision_score(y, proba),
        "Threshold": threshold,
        "Recall": recall_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred),
        "Accuracy": accuracy_score(y, pred),
        "Brier": brier_score_loss(y, proba),
    }


def plot_roc(y, probas: dict, ax=None):
    ax = ax or plt.gca()
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], color="#bdbdbd", lw=1, ls="--", label="Random")
    ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve")
    ax.legend(loc="lower right")
    return ax


def plot_pr(y, probas: dict, ax=None):
    ax = ax or plt.gca()
    for name, p in probas.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, label=f"{name} (AP = {average_precision_score(y, p):.3f})")
    ax.axhline(np.mean(y), color="#bdbdbd", lw=1, ls="--", label=f"Base rate ({np.mean(y):.1%})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    ax.legend(loc="upper right")
    return ax


def plot_confusion(y, pred, title: str, ax=None, labels=("On time", "Late > 30d")):
    ax = ax or plt.gca()
    disp = ConfusionMatrixDisplay.from_predictions(
        y, pred, display_labels=list(labels), cmap="Blues",
        colorbar=False, ax=ax, values_format=",d",
    )
    disp.ax_.set_title(title)
    disp.ax_.grid(False)
    disp.ax_.set(xlabel="Predicted", ylabel="Actual")
    return ax


def decile_table(y, proba, n: int = 10) -> pd.DataFrame:
    """Event rate per score band - shows whether the model ranks risk well."""
    df = pd.DataFrame({"y": np.asarray(y), "p": proba})
    df["band"] = pd.qcut(df["p"].rank(method="first"), n, labels=range(1, n + 1))
    t = df.groupby("band", observed=True).agg(count=("y", "size"), events=("y", "sum"),
                                              mean_prob=("p", "mean"))
    t["event_rate"] = t["events"] / t["count"]
    t["cumulative_capture"] = t["events"][::-1].cumsum()[::-1] / t["events"].sum()
    return t


def plot_calibration(y, probas: dict, ax=None, bins: int = 10):
    """Calibration curve: does the predicted probability match the observed frequency?"""
    ax = ax or plt.gca()
    limit = 0
    for name, p in probas.items():
        observed, predicted = calibration_curve(y, p, n_bins=bins, strategy="quantile")
        ax.plot(predicted, observed, marker="o", ms=5, label=f"{name} (Brier = {brier_score_loss(y, p):.4f})")
        limit = max(limit, observed.max(), predicted.max())
    limit = min(1.0, limit * 1.1)
    ax.plot([0, limit], [0, limit], color="#bdbdbd", lw=1, ls="--", label="Perfect calibration")
    ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="Predicted probability (band mean)",
           ylabel="Observed late-payment rate", title="Calibration curve - out-of-time test")
    ax.legend(loc="upper left", fontsize=9)
    return ax
