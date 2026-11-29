"""Modeling pipelines: preprocessing + classifier + hyperparameter grid.

Class imbalance is handled by default with `class_weight="balanced"`.
To compare with SMOTE use `use_smote=True` (requires `imbalanced-learn`):
SMOTE goes INSIDE the pipeline, so it is only applied to the training part of
each cross-validation fold - never to the test data.
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import RANDOM_STATE
from .features import CATEGORICAL, NUMERIC, DropRedundant, Winsorizer


def _categorical():
    return Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])


def linear_preprocessing() -> ColumnTransformer:
    """Numeric: impute -> winsorize -> log1p -> drop redundant (|r| > 0.75) -> scale.
    Categorical: impute 'Unknown' -> one-hot."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("outliers", Winsorizer(0.005, 0.995)),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("redundancy", DropRedundant(0.75)),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", _categorical(), CATEGORICAL)],
                             verbose_feature_names_out=False)


def tree_preprocessing() -> ColumnTransformer:
    """Trees need no scaling, log transform or redundancy removal."""
    return ColumnTransformer([("num", SimpleImputer(strategy="median"), NUMERIC),
                              ("cat", _categorical(), CATEGORICAL)],
                             verbose_feature_names_out=False)


def _pipeline(prep, model, use_smote: bool):
    if use_smote:
        try:
            from imblearn.over_sampling import SMOTE
            from imblearn.pipeline import Pipeline as ImbPipeline
        except ImportError as e:  # pragma: no cover
            raise ImportError("Install 'imbalanced-learn' to use SMOTE.") from e
        return ImbPipeline([("prep", prep), ("smote", SMOTE(random_state=RANDOM_STATE)), ("model", model)])
    return Pipeline([("prep", prep), ("model", model)])


def build_models(use_smote: bool = False) -> dict:
    """Return {name: (pipeline, parameter_grid)}."""
    weight = None if use_smote else "balanced"
    models = {
        "Logistic Regression": (
            _pipeline(linear_preprocessing(),
                      LogisticRegression(class_weight=weight, max_iter=2000), use_smote),
            {"model__C": [0.01, 0.1, 1.0]},
        ),
        "Random Forest": (
            _pipeline(tree_preprocessing(),
                      RandomForestClassifier(n_estimators=150, max_samples=0.5, class_weight=weight,
                                             n_jobs=-1, random_state=RANDOM_STATE), use_smote),
            {"model__max_depth": [8, 12], "model__min_samples_leaf": [20, 100]},
        ),
        "Gradient Boosting": (
            _pipeline(tree_preprocessing(),
                      HistGradientBoostingClassifier(max_iter=300, early_stopping=True, class_weight=weight,
                                                     random_state=RANDOM_STATE), use_smote),
            {"model__learning_rate": [0.05, 0.1], "model__max_depth": [3, 6]},
        ),
    }
    for pipe, _ in models.values():
        pipe.set_output(transform="pandas")
    return models
