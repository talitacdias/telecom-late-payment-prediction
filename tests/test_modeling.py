"""Tests for modeling, business logic, explanations and monitoring (small datasets)."""
import numpy as np
import pandas as pd
import pytest

from src.business import compare_policies, expected_gain, policy_outcome
from src.config import ACTION_COST, ACTION_EFFICACY, ID_COL, SNAPSHOT_COL, TARGET
from src.data import simulate_raw_data
from src.evaluate import best_f1_threshold, ks, metrics
from src.explain import SubstitutionExplainer
from src.feature_engineering import build_features
from src.features import CATEGORICAL, NUMERIC, DropRedundant, Winsorizer, model_columns
from src.models import build_models
from src.monitoring import psi
from src.train import bootstrap_auc_difference, split_by_snapshot


@pytest.fixture(scope="module")
def table():
    customers, bills = simulate_raw_data(n=2_500, seed=0)
    return build_features(bills, customers)


@pytest.fixture(scope="module")
def fitted_model(table):
    train = table[table[SNAPSHOT_COL] <= "2025-08-01"]
    pipe, _ = build_models()["Logistic Regression"]
    return pipe.fit(train[model_columns(table)], train[TARGET].astype(int)), train


# ---------------- data and split ----------------
def test_simulation_is_reproducible():
    a, b = simulate_raw_data(n=300, seed=7), simulate_raw_data(n=300, seed=7)
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x, y)


def test_table_has_all_model_columns(table):
    assert set(NUMERIC + CATEGORICAL) <= set(model_columns(table))
    assert not table.duplicated([ID_COL, SNAPSHOT_COL]).any()


def test_time_split_has_no_overlap(table):
    p = split_by_snapshot(table)
    assert p["train"][SNAPSHOT_COL].max() < p["validation"][SNAPSHOT_COL].min()
    assert p["validation"][SNAPSHOT_COL].max() < p["test"][SNAPSHOT_COL].min()
    assert "2025-11-01" not in set(pd.concat(p.values())[SNAPSHOT_COL])  # immature target


# ---------------- transformers ----------------
def test_winsorizer_learns_on_train():
    w = Winsorizer(0.05, 0.95).fit(pd.DataFrame({"x": np.arange(100.0)}))
    out = w.transform(pd.DataFrame({"x": [-1000.0, 50.0, 1000.0]}))
    assert out["x"].tolist() == pytest.approx([4.95, 50.0, 94.05])


def test_drop_redundant_keeps_the_one_most_related_to_target():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    strong = y + rng.normal(0, 0.5, 500)
    X = pd.DataFrame({"weak_copy": strong + rng.normal(0, 0.2, 500), "strong": strong,
                      "independent": rng.normal(size=500)})
    t = DropRedundant(0.75).fit(X, y)
    assert t.dropped_ == ["weak_copy"]
    assert list(t.transform(X).columns) == ["strong", "independent"]


# ---------------- models ----------------
@pytest.mark.parametrize("name", ["Logistic Regression", "Random Forest", "Gradient Boosting"])
def test_pipelines_fit_and_predict(table, name):
    sample = table.sample(4_000, random_state=0)
    X, y = sample[model_columns(table)], sample[TARGET].astype(int)
    pipe, _ = build_models()[name]
    proba = pipe.fit(X, y).predict_proba(X)[:, 1]
    assert proba.shape == (len(X),) and ((proba >= 0) & (proba <= 1)).all()


def test_unseen_category_does_not_break(fitted_model, table):
    pipe, _ = fitted_model
    new = table[model_columns(table)].head(3).assign(plan="Nonexistent Plan", acquisition_channel=np.nan)
    assert pipe.predict_proba(new).shape == (3, 2)


def test_bootstrap_detects_better_model():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2_000)
    bad, good = rng.random(2_000), y * 0.5 + rng.random(2_000)
    diffs = bootstrap_auc_difference(y, bad, good, groups=np.arange(2_000), n=50)
    assert np.percentile(diffs, 2.5) > 0


# ---------------- metrics, business, explanations, monitoring ----------------
def test_metrics_perfect_model():
    y, p = np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])
    m = metrics(y, p)
    assert m["ROC AUC"] == 1 and m["Recall"] == 1 and ks(y, p) == 1
    assert 0.2 < best_f1_threshold(y, p) <= 0.8


def test_business_math():
    loss = np.array([100.0, 100.0])
    assert expected_gain(np.array([1.0, 0.0]), loss) == pytest.approx(
        [ACTION_EFFICACY * 100 - ACTION_COST, -ACTION_COST])
    r = policy_outcome(y=[1, 0], contact=[True, True], loss=loss)
    assert r["estimated net gain ($)"] == pytest.approx(ACTION_EFFICACY * 100 - 2 * ACTION_COST)
    t = compare_policies(np.array([1, 0, 0, 0]), np.array([0.9, 0.1, 0.1, 0.1]), np.full(4, 100.0))
    assert t.loc["Contact nobody", "estimated net gain ($)"] == 0


def test_explanation_points_to_risk_raising_variables(fitted_model):
    pipe, train = fitted_model
    X = train[model_columns(train)]
    explainer = SubstitutionExplainer(pipe, X)
    customer = X.iloc[[0]].copy()
    customer[["late_count_3m", "severe_late_count_12m", "days_late_max_6m"]] = [3, 4, 60]
    effects = explainer.contributions(customer).iloc[0]
    assert effects[["late_count_3m", "severe_late_count_12m", "days_late_max_6m"]].sum() > 0
    assert explainer.top_reasons(customer)["reason_1"].iloc[0] != ""


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5_000)
    assert psi(a, rng.normal(size=5_000)) < 0.05        # same distribution
    assert psi(a, rng.normal(1.0, 1, 5_000)) > 0.25     # shifted
