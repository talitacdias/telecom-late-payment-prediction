# Predicting Late Bill Payments — Telecom

**Author:** Talita Dias

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

An end-to-end data science project: a fictitious telecom operator wants to **predict, every month, which postpaid customers will pay their next bill more than 30 days late** and decide **who is worth** a preventive collections action.

> ⚠️ **100% simulated data** (`src/data.py`). The operator, customers and amounts are fictitious.

```
raw data (data lake)  ─►  features per snapshot  ─►  model + calibration  ─►  decision and monitoring
customers + bills         PySpark | pandas           out-of-time validation   expected gain, PSI, explanations
```

## Results (out-of-time test: Dec/2025 snapshot, 12k customers)

| | |
|---|---|
| **Model** | Calibrated Logistic Regression (no more complex model was consistently better in the bootstrap) |
| **ROC AUC / KS** | 0.740 / 0.36 |
| **Calibration** | 6.3% predicted vs. 5.9% actual |
| **Top 10% by score** | holds 35% of severe late payers |
| **Contact rule** | contacts 9.5% of customers, reaches 32% of severe late payers |
| **Estimated net gain in the month*** | **$4.3k** (contacting everyone: **−$39.4k**) |

\* *Estimate based on fictitious assumptions (action cost, 30% efficacy, loss per late payment), not a measured result. The real gain can only be measured with an A/B test.*

![Gain curve](reports/figures/gain_curve.png)

📄 **Business report:** [`reports/model_report.md`](reports/model_report.md) (also as PDF)
🧭 **Why each decision was made:** [`docs/decisions.md`](docs/decisions.md)
📓 **Full analysis:** [`notebooks/late_payment_prediction.ipynb`](notebooks/late_payment_prediction.ipynb)

## What this project demonstrates

| Topic | Where |
|---|---|
| **Point-in-time** features: each bill's payment status is rebuilt as it was known on the cutoff date | `src/feature_engineering.py`, `tests/test_feature_engineering.py` |
| Feature engineering in **PySpark** (broadcast range join + conditional aggregations), with a pandas twin and a **parity test** | `src/feature_engineering_spark.py`, `src/feature_engineering.py` |
| **Out-of-time validation**, with a snapshot dropped for target maturity | `src/config.py`, `src/train.py` |
| **Customer-grouped** cross-validation | `src/train.py` |
| Model selection by **bootstrap** (simplicity until proven otherwise) | `src/train.py` |
| Probability **calibration** | `src/train.py` |
| **Estimated financial impact**: expected-gain rule, gain curve, sensitivity to assumptions | `src/business.py` |
| Customer-level **explanations** in percentage points | `src/explain.py` |
| **Monitoring**: PSI and per-snapshot performance | `src/monitoring.py` |
| **Batch scoring** producing a file for Collections | `src/score.py` |
| Automated tests + **GitHub Actions** (with Java and PySpark) | `tests/`, `.github/workflows/` |

## Assumptions and limitations

- **100% simulated data.** The numbers demonstrate the method, not a real business.
- **Estimated financial gain.** The effect of the preventive action was never observed; efficacy, cost and loss are assumptions. Only an A/B test measures the real gain.
- **Full loss of the bill** on a severe delay: a simplification that tends to overstate the gain (`docs/decisions.md`, D15).
- **Customer data with current values** in every snapshot: valid in the simulation; real data would need the customer data history (D14).
- **Target = following month's bill** (due ~6 weeks after the cutoff), chosen to give the preventive action time to work (D2).
- **pandas × PySpark parity** is checked on GitHub Actions; locally the test only runs with PySpark and Java installed.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.data                            # 1. generate raw data
python -m src.feature_engineering_spark       # 2a. features with PySpark (requires Java 17+)
python -m src.feature_engineering             # 2b. ...or with pandas
python -m src.train                           # 3. train, select and calibrate the model
python -m src.score --snapshot 2025-12-01     # 4. score a snapshot (file for Collections)
pytest                                        # tests

pip install jupyterlab && jupyter lab notebooks/late_payment_prediction.ipynb
```

## Project structure

```
├── src/
│   ├── config.py                    # paths, snapshot dates, business assumptions
│   ├── data.py                      # raw data simulation
│   ├── feature_engineering_spark.py # snapshot features in PySpark
│   ├── feature_engineering.py       # same logic in pandas
│   ├── features.py                  # feature lists and transformers
│   ├── models.py                    # pipelines and hyperparameter grids
│   ├── train.py                     # time split, search, selection, calibration
│   ├── business.py                  # expected gain and contact policies
│   ├── explain.py                   # customer-level explanations
│   ├── monitoring.py                # PSI and per-snapshot performance
│   ├── score.py                     # batch scoring
│   └── evaluate.py                  # metrics and charts
├── notebooks/                       # full analysis, with outputs
├── reports/                         # report, figures and tables
├── docs/decisions.md                # decision log
└── tests/                           # pytest
```

## Tech stack

Python · PySpark · pandas · NumPy · scikit-learn · matplotlib · pytest · GitHub Actions

## Author

**Talita Dias**

## License

MIT — see [LICENSE](LICENSE).
