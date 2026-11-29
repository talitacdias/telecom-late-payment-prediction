"""Feature engineering in PySpark.

Same logic as ``feature_engineering.py`` (read the "point-in-time" explanation
there), written to scale to millions of customers on a cluster. Instead of
looping over snapshots, everything happens in a single query:

1. Build a tiny table with the snapshots and their cutoff dates.
2. Join each bill to every snapshot whose previous 13 months contain it (a
   "range join"; the snapshot table is tiny, so Spark broadcasts it to every
   node). 13 months because payment windows look at bills that are DUE
   (months 1..12) and usage windows at months 0..11.
3. For each bill x snapshot pair, compute the payment status AS IT WAS KNOWN
   on the cutoff date (due? open? days late observed).
4. A single ``groupBy(customer, snapshot)`` computes every window with
   conditional aggregations (``F.when``).
5. The target comes from another join: the FINAL delay of the next month's bill.

Local usage:
    pip install pyspark            # requires Java 17+
    python -m src.feature_engineering_spark

On a cluster (Databricks, EMR, Dataproc), swap the CSVs for data lake tables,
e.g. ``spark.table("bronze.monthly_bills")``.
"""
from __future__ import annotations

import argparse

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from .config import BILLS_CSV, CUSTOMERS_CSV, ID_COL, MODELING_TABLE, SNAPSHOT_COL, TARGET, WINDOWS
from .feature_engineering import LONGEST_WINDOW, NEVER_LATE, default_snapshots


def create_session(app: str = "late-payment-features") -> SparkSession:
    return (SparkSession.builder.appName(app)
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.sql.shuffle.partitions", "8")
            .getOrCreate())


def _div(num: str, den: str):
    """Safe division: null when the denominator is zero or null.

    Spark 4 enables ANSI mode by default and division by zero raises an error;
    here the result becomes null, like pandas' NaN.
    """
    return F.when(F.col(den) != 0, F.col(num) / F.col(den))


def _months_between(end, start):
    """Whole months from `start` to `end` (dates are always the 1st of the month)."""
    return F.round(F.months_between(end, start)).cast("int")


def build_features(bills: DataFrame, customers: DataFrame, snapshots: list[str] | None = None) -> DataFrame:
    spark = bills.sparkSession
    snapshots = snapshots or default_snapshots()
    df_snapshots = (spark.createDataFrame([(s,) for s in snapshots], [SNAPSHOT_COL])
                         .withColumn("ref", F.col(SNAPSHOT_COL).cast("date"))
                         .withColumn("cutoff", F.last_day("ref")))

    b = (bills.withColumn("month", F.col("billing_month").cast("date"))
              .withColumn("due", F.col("due_date").cast("date"))
              .withColumn("paid", F.col("payment_date").cast("date")))

    # ---- 1. Each bill joins every snapshot whose previous 13 months contain it ----
    hist = (b.join(F.broadcast(df_snapshots),
                   (b["month"] <= df_snapshots["ref"])
                   & (b["month"] > F.add_months(df_snapshots["ref"], -(LONGEST_WINDOW + 1))))
              .withColumn("months_ago", _months_between(F.col("ref"), F.col("month"))))

    # ---- 2. Payment status as known on the cutoff date ----
    hist = (hist
            .withColumn("is_due", F.col("due") <= F.col("cutoff"))
            # empty payment date = not paid yet (see the docstring of feature_engineering.py)
            .withColumn("is_open", F.col("is_due") & (F.col("paid").isNull() | (F.col("paid") > F.col("cutoff"))))
            .withColumn("days_late_observed", F.when(
                F.col("is_due"),
                F.greatest(F.datediff(F.least(F.col("paid"), F.col("cutoff")), F.col("due")), F.lit(0))))
            .withColumn("was_late", (F.coalesce(F.col("days_late_observed"), F.lit(0)) > 0).cast("int"))
            .withColumn("severe_late", (F.coalesce(F.col("days_late_observed"), F.lit(0)) > 30).cast("int")))

    def usage(k: int, column: str, outside=None):
        """Value within the last k months (0..k-1); `outside` (null by default) otherwise."""
        expr = F.when(F.col("months_ago") < k, F.col(column))
        return expr.otherwise(outside) if outside is not None else expr

    def payment(k: int, column: str, outside=None):
        """Value within the last k bills that are DUE (months 1..k)."""
        expr = F.when(F.col("is_due") & (F.col("months_ago") <= k), F.col(column))
        return expr.otherwise(outside) if outside is not None else expr

    # ---- 3. A single groupBy computes every window ----
    aggs = [F.sum((F.col("months_ago") < LONGEST_WINDOW).cast("int")).alias("months_of_history"),
            F.sum(F.col("is_due").cast("int")).alias("bills_due_12m"),
            F.max(F.when(F.col("months_ago") == 0, 1)).alias("_active_at_snapshot")]
    for k in WINDOWS:
        aggs += [
            F.avg(usage(k, "bill_amount")).alias(f"bill_avg_{k}m"),
            F.avg(usage(k, "data_usage_gb")).alias(f"data_gb_avg_{k}m"),
            F.sum(payment(k, "was_late", F.lit(0))).alias(f"late_count_{k}m"),
            F.sum(usage(k, "support_calls", F.lit(0))).alias(f"support_calls_{k}m"),
        ]
    aggs += [
        F.avg(usage(3, "voice_minutes")).alias("voice_min_avg_3m"),
        F.avg(usage(12, "voice_minutes")).alias("voice_min_avg_12m"),
        F.max(usage(12, "bill_amount")).alias("bill_max_12m"),
        F.stddev_samp(usage(12, "bill_amount")).alias("bill_std_12m"),
        F.max(payment(6, "days_late_observed")).alias("days_late_max_6m"),
        F.max(payment(12, "days_late_observed")).alias("days_late_max_12m"),
        F.avg(payment(12, "days_late_observed")).alias("days_late_avg_12m"),
        F.sum(payment(12, "severe_late", F.lit(0))).alias("severe_late_count_12m"),
        F.sum(F.col("is_open").cast("int")).alias("open_bills"),
        F.min(F.when(F.col("was_late") == 1, F.col("months_ago"))).alias("months_since_last_late"),
    ]
    f = (hist.groupBy(ID_COL, SNAPSHOT_COL, "ref").agg(*aggs)
             .filter(F.col("_active_at_snapshot") == 1).drop("_active_at_snapshot")  # active customers only
             .withColumn("bill_cv_12m", _div("bill_std_12m", "bill_avg_12m")).drop("bill_std_12m")
             .withColumn("pct_on_time_12m", 1 - _div("late_count_12m", "bills_due_12m"))
             .drop("bills_due_12m")
             .withColumn("months_since_last_late",
                         F.coalesce(F.col("months_since_last_late"), F.lit(NEVER_LATE)))
             .withColumn("bill_trend_3_12", _div("bill_avg_3m", "bill_avg_12m"))
             .withColumn("data_trend_3_12", _div("data_gb_avg_3m", "data_gb_avg_12m")))

    # ---- 4. Target: FINAL delay of next month's bill > 30 days ----
    target = b.select(ID_COL, F.add_months(F.col("month"), -1).alias("ref"),
                      F.when(F.col("paid").isNull(), 1)  # no payment = more than 30 days late
                       .otherwise((F.datediff(F.col("paid"), F.col("due")) > 30).cast("int")).alias(TARGET))
    f = f.join(target, on=[ID_COL, "ref"], how="left")

    # ---- 5. Customer data + tenure at the snapshot date ----
    table = (customers.join(f, on=ID_COL, how="inner")
                      .withColumn("tenure_months",
                                  _months_between(F.col("ref"), F.col("signup_date").cast("date")) + 1)
                      .drop("signup_date", "ref"))

    numeric = [c for c, t in table.dtypes
               if t in ("int", "bigint", "double", "float") and c not in (ID_COL, TARGET)]
    table = table.select(*[F.round(F.col(c).cast("double"), 4).alias(c) if c in numeric else F.col(c)
                           for c in table.columns])
    cols = [SNAPSHOT_COL, ID_COL] + [c for c in table.columns if c not in (SNAPSHOT_COL, ID_COL)]
    return table.select(*cols).orderBy(SNAPSHOT_COL, ID_COL)


def main(bills_path=str(BILLS_CSV), customers_path=str(CUSTOMERS_CSV),
         output=str(MODELING_TABLE.with_suffix(""))):
    spark = create_session()
    bills = spark.read.csv(bills_path, header=True, inferSchema=True)
    customers = spark.read.csv(customers_path, header=True, inferSchema=True)

    table = build_features(bills, customers).cache()
    print(f"Modeling table: {table.count():,} rows (customer x snapshot) x {len(table.columns)} columns")

    # Parquet partitioned by snapshot: the standard layout in data lakes
    table.write.mode("overwrite").partitionBy(SNAPSHOT_COL).parquet(output + "_parquet")
    print(f"Saved to {output}_parquet/")
    spark.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Feature engineering with PySpark")
    p.add_argument("--bills", default=str(BILLS_CSV))
    p.add_argument("--customers", default=str(CUSTOMERS_CSV))
    p.add_argument("--output", default=str(MODELING_TABLE.with_suffix("")))
    a = p.parse_args()
    main(a.bills, a.customers, a.output)
