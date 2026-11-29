"""End-to-end training.

Steps (one function each, in the order they happen):

1. ``split_by_snapshot``  - TIME-BASED split: train (past), validation (recent
                            past) and out-of-time test (future).
2. ``tune_hyperparameters`` - grid search on train with cross-validation
                            GROUPED by customer (the same customer appears in
                            several snapshots and must not sit on both sides
                            of a fold).
3. ``select_model``       - compares models on validation and keeps the
                            simplest one unless another is consistently better.
4. ``calibrate``          - adjusts probabilities on validation so that a score
                            of 0.20 means ~20% chance of a late payment.
5. ``save_model``         - stores model + metadata for the scoring script.

Usage:
    python -m src.train            # class_weight="balanced"
    python -m src.train --smote    # SMOTE inside the pipeline (requires imbalanced-learn)
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from .config import (CV_FOLDS, FINAL_MODEL, ID_COL, MODELING_TABLE, RANDOM_STATE, REPORTS_DIR,
                     SNAPSHOT_COL, TARGET, TEST_SNAPSHOT, TRAIN_SNAPSHOTS, VALIDATION_SNAPSHOTS)
from .features import model_columns
from .models import build_models

# Baseline model: the simplest and most explainable. We only switch to a more
# complex model if it is CONSISTENTLY better on validation.
SIMPLE_MODEL = "Logistic Regression"
N_BOOTSTRAP = 300


def load_modeling_table() -> pd.DataFrame:
    """Read the modeling table; if missing, generate raw data and features (pandas)."""
    if not MODELING_TABLE.exists():
        from .data import save_raw_data
        from .feature_engineering import main as build
        save_raw_data()
        build()
    return pd.read_csv(MODELING_TABLE)


def split_by_snapshot(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Train / validation / out-of-time test, using the dates defined in config.py."""
    snap = df[SNAPSHOT_COL]
    parts = {
        "train": df[snap.between(*TRAIN_SNAPSHOTS)],
        "validation": df[snap.between(*VALIDATION_SNAPSHOTS)],
        "test": df[snap == TEST_SNAPSHOT],
    }
    return {k: v.reset_index(drop=True) for k, v in parts.items()}


def X_y(df: pd.DataFrame):
    return df[model_columns(df)], df[TARGET].astype(int)


def tune_hyperparameters(train: pd.DataFrame, use_smote: bool = False, verbose: int = 0) -> dict:
    """Grid search (ROC AUC) with customer-grouped cross-validation."""
    X, y = X_y(train)
    cv = StratifiedGroupKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, (pipe, grid) in build_models(use_smote).items():
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1, verbose=verbose)
        search.fit(X, y, groups=train[ID_COL])
        results[name] = {"model": search.best_estimator_, "best_params": search.best_params_,
                         "cv_auc": search.best_score_}
    return results


def bootstrap_auc_difference(y, prob_a, prob_b, groups, n: int = N_BOOTSTRAP) -> np.ndarray:
    """AUC difference (b - a) over `n` resamples of the validation data.

    We resample CUSTOMERS (not rows): the same customer appears in more than one
    snapshot, and treating those rows as independent would give false precision.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    y, prob_a, prob_b = np.asarray(y), np.asarray(prob_a), np.asarray(prob_b)
    customers, idx = np.unique(np.asarray(groups), return_inverse=True)
    rows_per_customer = pd.Series(np.arange(len(y))).groupby(idx).apply(np.array).to_numpy()
    diffs = []
    for _ in range(n):
        drawn = rng.integers(0, len(customers), len(customers))
        rows = np.concatenate(rows_per_customer[drawn])
        diffs.append(roc_auc_score(y[rows], prob_b[rows]) - roc_auc_score(y[rows], prob_a[rows]))
    return np.array(diffs)


def select_model(results: dict, validation: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """Keep Logistic Regression unless another model is consistently better.

    "Consistently" = the 95% bootstrap interval of the AUC difference lies
    entirely above zero. If the interval includes zero, the advantage may be
    sampling noise - and simplicity and explainability win.
    """
    X, y = X_y(validation)
    probs = {name: r["model"].predict_proba(X)[:, 1] for name, r in results.items()}
    table = pd.DataFrame({
        "CV AUC (train)": {n: r["cv_auc"] for n, r in results.items()},
        "Validation AUC": {n: roc_auc_score(y, p) for n, p in probs.items()},
    })
    chosen, best_gain = SIMPLE_MODEL, 0.0
    for name in results:
        if name == SIMPLE_MODEL:
            continue
        diffs = bootstrap_auc_difference(y, probs[SIMPLE_MODEL], probs[name], validation[ID_COL])
        ci = np.percentile(diffs, [2.5, 97.5])
        table.loc[name, "AUC gain vs. LR (95% CI)"] = f"{diffs.mean():+.4f} [{ci[0]:+.4f}; {ci[1]:+.4f}]"
        if ci[0] > 0 and diffs.mean() > best_gain:
            chosen, best_gain = name, diffs.mean()
    table["selected"] = table.index == chosen
    return chosen, table


def calibrate(model, validation: pd.DataFrame, method: str = "sigmoid"):
    """Recalibrate probabilities on validation (the model itself stays frozen).

    Why calibrate? We trained with class_weight="balanced", which inflates the
    probabilities of the rare class on purpose. That does not hurt the
    RANKING of customers (AUC), but the score stops being a real probability.
    The business rule (expected gain = P x efficacy x loss - cost) needs real
    probabilities.
    """
    X, y = X_y(validation)
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method=method)
    return calibrated.fit(X, y)


def save_model(name: str, calibrated_model, base_model, train: pd.DataFrame, table: pd.DataFrame):
    """Store model + everything the scoring script and monitoring need."""
    X_train, _ = X_y(train)
    FINAL_MODEL.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "name": name,
        "model": calibrated_model,       # use this to score (calibrated probability)
        "base_model": base_model,        # pipeline without calibration
        "columns": model_columns(train),
        "train_snapshots": TRAIN_SNAPSHOTS,
        "validation_snapshots": VALIDATION_SNAPSHOTS,
        # reference sample for monitoring (PSI) and explanations
        "reference": train.sample(min(20_000, len(train)), random_state=RANDOM_STATE)[
            model_columns(train)].reset_index(drop=True),
        "reference_scores": calibrated_model.predict_proba(X_train)[:, 1],
        "model_comparison": table,
    }
    joblib.dump(artifact, FINAL_MODEL)
    return artifact


def main(use_smote: bool = False):
    df = load_modeling_table()
    parts = split_by_snapshot(df)
    for name, part in parts.items():
        print(f"{name:>10}: {len(part):>7,} rows | {part[SNAPSHOT_COL].min()} to {part[SNAPSHOT_COL].max()}"
              f" | late rate = {part[TARGET].mean():.2%}")

    results = tune_hyperparameters(parts["train"], use_smote)
    name, table = select_model(results, parts["validation"])
    base_model = results[name]["model"]
    final_model = calibrate(base_model, parts["validation"])

    X_test, y_test = X_y(parts["test"])
    prob = final_model.predict_proba(X_test)[:, 1]
    table.loc[name, "OOT test AUC"] = roc_auc_score(y_test, prob)
    save_model(name, final_model, base_model, parts["train"], table)

    REPORTS_DIR.mkdir(exist_ok=True)
    table.round(4).to_csv(REPORTS_DIR / "model_comparison.csv")
    print("\n" + table.round(4).to_string())
    print(f"\nSelected model: {name} (calibrated) -> {FINAL_MODEL}")
    print(f"Actual rate on test: {y_test.mean():.2%} | mean predicted: {np.mean(prob):.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train, select and calibrate the model")
    parser.add_argument("--smote", action="store_true", help="use SMOTE inside the pipeline")
    main(parser.parse_args().smote)
