"""Feature engineering tests.

A small hand-made example where every number can be checked by hand. The
main focus is POINT-IN-TIME correctness: nothing that happened after the
cutoff date may show up in the features.
"""
import numpy as np
import pandas as pd
import pytest

from src.config import ID_COL, SNAPSHOT_COL, TARGET
from src.data import simulate_raw_data
from src.feature_engineering import NEVER_LATE, build_features

SNAPSHOT = "2025-12-01"  # cutoff date: 2025-12-31


def _example():
    """Customer 1 (since Sep/2025). Each bill is due on the 10th of the following month.

        bill   | due    | paid on | final delay | what was known on Dec 31
        Sep    | Oct 10 | Nov 19  | 40 days     | paid 40 days late
        Oct    | Nov 10 | Nov 05  | on time     | paid on time
        Nov    | Dec 10 | Jan 24  | 45 days     | OPEN, 21 days late at the cutoff
        Dec    | Jan 10 | Jan 09  | on time     | not due yet: no information
        Jan/26 | Feb 10 | Mar 25  | 43 days     | the TARGET of the Dec snapshot (> 30 -> 1)

    Customer 2 (since Dec/2025): only the Dec bill (not due at the cutoff);
    pays Jan/26 on time -> target 0. No data metering.
    """
    bills = pd.DataFrame({
        ID_COL: [1, 1, 1, 1, 1, 2, 2],
        "billing_month": ["2025-09-01", "2025-10-01", "2025-11-01", "2025-12-01", "2026-01-01",
                          "2025-12-01", "2026-01-01"],
        "bill_amount": [40.0, 60.0, 80.0, 100.0, 999.0, 50.0, 50.0],
        "data_usage_gb": [30.0, 10.0, 10.0, 10.0, 1.0, np.nan, np.nan],
        "voice_minutes": [100, 100, 100, 100, 1, 10, 10],
        "support_calls": [5, 2, 0, 1, 9, 0, 0],
        "due_date": ["2025-10-10", "2025-11-10", "2025-12-10", "2026-01-10", "2026-02-10",
                     "2026-01-10", "2026-02-10"],
        "payment_date": ["2025-11-19", "2025-11-05", "2026-01-24", "2026-01-09", "2026-03-25",
                         "2026-01-10", "2026-02-10"],
    })
    customers = pd.DataFrame({ID_COL: [1, 2], "signup_date": ["2025-09-01", "2025-12-01"],
                              "plan": ["Basic", "Family"]})
    return bills, customers


def _customer(table, cid, snapshot=SNAPSHOT):
    return table[table[SNAPSHOT_COL] == snapshot].set_index(ID_COL).loc[cid]


@pytest.fixture(scope="module")
def example_table():
    return build_features(*_example(), snapshots=["2025-10-01", "2025-11-01", SNAPSHOT])


def test_billing_and_usage_features(example_table):
    c1 = _customer(example_table, 1)
    assert c1["months_of_history"] == 4
    assert c1["bill_avg_3m"] == pytest.approx(80.0)       # Dec, Nov, Oct
    assert c1["bill_avg_12m"] == pytest.approx(70.0)
    assert c1["bill_max_12m"] == 100                      # the Jan/26 bill (999) is not used
    assert c1["support_calls_3m"] == 3 and c1["support_calls_12m"] == 8
    assert c1["data_trend_3_12"] == pytest.approx(10 / 15, abs=1e-4)
    assert c1["tenure_months"] == 4                       # Sep, Oct, Nov, Dec


def test_payment_uses_only_what_was_known_at_cutoff(example_table):
    c1 = _customer(example_table, 1)
    # bills due by Dec 31: Sep (40 days), Oct (on time), Nov (open, 21 days)
    assert c1["late_count_3m"] == 2
    assert c1["open_bills"] == 1
    assert c1["days_late_max_12m"] == 40                  # and NOT 45 (the Nov bill's final delay)
    assert c1["days_late_avg_12m"] == pytest.approx((40 + 0 + 21) / 3, abs=1e-4)
    assert c1["severe_late_count_12m"] == 1               # Nov had not passed 30 days at the cutoff
    assert c1["months_since_last_late"] == 1
    assert c1["pct_on_time_12m"] == pytest.approx(1 / 3, abs=1e-4)


def test_same_bill_seen_at_different_cutoffs(example_table):
    # On Oct 31, the September bill (due Oct 10, paid Nov 19) had been open for 21 days.
    oct_ = _customer(example_table, 1, "2025-10-01")
    assert oct_["open_bills"] == 1 and oct_["days_late_max_12m"] == 21
    # By Nov 30 it had been paid: the known delay becomes the final one, 40 days.
    nov = _customer(example_table, 1, "2025-11-01")
    assert nov["open_bills"] == 0 and nov["days_late_max_12m"] == 40


def test_target_uses_final_delay_of_next_month(example_table):
    assert _customer(example_table, 1)[TARGET] == 1                  # Jan/26: 43 days
    assert _customer(example_table, 1, "2025-11-01")[TARGET] == 0    # Dec: on time
    assert _customer(example_table, 1, "2025-10-01")[TARGET] == 1    # Nov: 45 days
    assert _customer(example_table, 2)[TARGET] == 0


def test_edge_cases(example_table):
    c2 = _customer(example_table, 2)
    assert c2["months_since_last_late"] == NEVER_LATE     # no bill due yet
    assert np.isnan(c2["pct_on_time_12m"])                # no bills due, % is undefined
    assert np.isnan(c2["days_late_max_12m"])
    assert np.isnan(c2["data_gb_avg_3m"])                 # no metering stays missing
    assert np.isnan(c2["bill_cv_12m"])                    # std of a single month is undefined
    # customer 2 only exists from December: not in earlier snapshots
    assert set(example_table.loc[example_table[SNAPSHOT_COL] < SNAPSHOT, ID_COL]) == {1}


def test_bill_without_payment_date_counts_as_unpaid():
    """Empty payment date = bill still unpaid when the data was extracted."""
    bills, customers = _example()
    bills.loc[(bills[ID_COL] == 1) & (bills["billing_month"] == "2025-11-01"), "payment_date"] = np.nan
    bills.loc[(bills[ID_COL] == 2) & (bills["billing_month"] == "2026-01-01"), "payment_date"] = np.nan
    table = build_features(bills, customers, snapshots=[SNAPSHOT])
    c1, c2 = _customer(table, 1), _customer(table, 2)
    assert c1["open_bills"] == 1                          # due Dec 10 with no payment
    assert c1["days_late_max_12m"] == 40                  # Nov: 21 days at cutoff; Sep: 40
    assert c2[TARGET] == 1                                # target with no payment = more than 30 days late


def test_pandas_pyspark_parity():
    """Runs only if PySpark is installed (it runs on GitHub Actions)."""
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    from src import feature_engineering_spark as fs

    customers, bills = simulate_raw_data(n=400, seed=1)
    bills.loc[bills.sample(frac=0.02, random_state=0).index, "payment_date"] = np.nan  # covers the null case
    snapshots = ["2025-06-01", "2025-12-01"]
    expected = build_features(bills, customers, snapshots=snapshots)

    def to_spark(df):
        # Build the Spark DataFrame from Python tuples (NaN -> None), without
        # relying on the pandas <-> Spark conversion, which changes across versions.
        def value(v):
            if pd.isna(v):
                return None
            return v.item() if hasattr(v, "item") else v
        rows = [tuple(value(v) for v in row) for row in df.itertuples(index=False)]
        return spark.createDataFrame(rows, schema=list(df.columns))

    spark = SparkSession.builder.master("local[2]").appName("parity-test").getOrCreate()
    try:
        result = fs.build_features(to_spark(bills), to_spark(customers), snapshots=snapshots)
        got = pd.DataFrame([r.asDict() for r in result.collect()])
    finally:
        spark.stop()

    assert len(got) == len(expected)
    num = list(expected.select_dtypes("number").columns)
    pd.testing.assert_frame_equal(
        got[num].astype(float).reset_index(drop=True),
        expected[num].astype(float).reset_index(drop=True), atol=1e-3)
