---
title: "Late Bill Payment Prediction Model — Results Report"
subtitle: "To: Collections & Credit Leadership · Telecom operator (fictitious) · Postpaid plans"
author: "Prepared by: Talita Dias"
date: "January 2026"
---

> **Note:** all data, customers and amounts in this report are **simulated** and serve to demonstrate the methodology. The $ values are **estimates** based on assumptions, not measured results.

## 1. Executive summary

**The problem.** Every month, about **6%** of postpaid customers pay their bill more than 30 days late, which creates collection costs and lost revenue. Collections has a preventive action (SMS + call + autopay offer) that costs $6 per customer. Contacting the whole base costs more than it saves.

**The solution.** A model that estimates, for each customer, the **probability of a severe late payment next month**, plus a rule that contacts only customers with a **positive expected gain**.

**Out-of-time test results** (Dec/2025, 12k customers, a period the model never saw):

| Indicator | Result |
|---|---|
| Customers contacted | **1,142 (9.5% of the base)** |
| Severe late payers reached | **229 of 707 (32%)** |
| **Estimated** net gain in the month* | **$4.3k** |
| If we contacted everyone* | estimated loss of $39.4k |
| Risk concentration | the top 10% by score have a **20.7%** late rate (3.5× the average) |

\* *Estimate: the model identifies who actually paid late, but the effect of the action was never observed. Efficacy, cost and loss are assumptions (section 6).*

**Recommendation.** Deploy the model as a **pilot with an A/B test** for 2 months: half of the flagged customers are contacted, half are not. This measures the action's real efficacy, the most uncertain assumption in the math, and turns the estimate into a measured result before full rollout.

## 2. Objective and event definition

- **Population:** postpaid customers active at the end of each month.
- **Predicted event:** the **following month's** bill being paid **more than 30 days late**. Predicting the January bill at the December close gives Collections ~6 weeks to act before its due date (Feb 10); the December bill would be due only a few days after scoring.
- **Use:** monthly scoring of the customer base and delivery of the contact list, with the reasons behind each flag.

Short delays were not considered because they usually resolve themselves and do not justify the cost of an action.

## 3. Data

| Source | Content | Volume |
|---|---|---|
| Customer master data | plan, region, acquisition channel, signup date, autopay, paperless billing | 12k customers |
| Monthly bills (Jan/2024 – Jan/2026) | amount, data and voice usage, support calls, due dates and payment dates | 266k records |

From the history, **~30 features per customer and month** were built over 3-, 6- and 12-month windows: frequency and length of late payments, open bills, time since the last delay, bill and usage trends, recent support calls and tenure. The processing was written in **PySpark** so it runs on the data lake with the full customer base.

**Timing matters.** Each feature uses only what was known on the last day of the snapshot month. For example, a bill due on Dec 10 and still unpaid on Dec 31 enters as **"open for 21 days"**, even if it later ended up 45 days late. This way the model never uses information that did not yet exist at decision time.

## 4. How the model was validated

The model was built the way it will be used: **learning from the past and tested on the future**.

![](figures/time_split.png)

- **Train:** Dec/2024 to Aug/2025. **Validation:** Sep–Oct/2025. **Test:** Dec/2025.
- The Nov/2025 snapshot was dropped: on training day, its outcome was not yet known.
- Three algorithms were compared. No more complex model was **consistently** better than **Logistic Regression** in a statistical test (bootstrap), so it was selected: it is the simplest and most transparent.

**Point of attention:** the late-payment rate rose from ~4.8% to ~6% from Sep/2025 on (economic downturn). That is why probabilities were **adjusted (calibrated) using the most recent months**.

## 5. Performance

| Metric (Dec/2025 test) | Value | Interpretation |
|---|---|---|
| ROC AUC | 0.740 | In 74% of pairs (one late payer and one on-time payer), the model gives higher risk to the late payer. |
| KS | 0.36 | Adequate separation between good and bad payers for a behavioral model. |
| Predicted vs. actual rate | 6.3% vs. 5.9% | Probabilities are reliable for financial calculations. |

![](figures/late_rate_by_score_decile.png)

Risk increases consistently across score bands. The highest-risk band has a late rate **more than 12 times higher** than the lowest-risk band (20.7% vs. 1.6%).

![](figures/calibration.png)

## 6. Estimated financial impact

> The values below are **not measured results**. The test shows who actually paid late, but nobody was contacted in the data: how much the action avoids is an assumption. The real gain will only be known with the A/B pilot.

Assumptions used (to be validated with the business):

| Assumption | Value |
|---|---|
| Action cost per customer | $6.00 |
| Efficacy (severe late payments avoided by the action) | 30% |
| Loss per severe late payment | $45 collections cost + the bill amount* |

\* *Simplification: assumes the whole bill is lost. Since many are paid later, the gain is likely **overstated**; the real loss figure should come from the credit team.*

![](figures/gain_curve.png)

| Policy (Dec/2025) | Contacted | Late payers reached | Estimated net gain |
|---|---|---|---|
| Contact nobody | 0 | 0% | $0 |
| Contact everyone | 12,000 | 100% | **−$39,377** |
| Top 10% by score | 1,200 | 35% | $3,228 |
| Top 20% by score | 2,400 | 52% | $1,484 |
| **Model rule (expected gain > 0)** | **1,142** | **32%** | **$4,310** |

The model rule beats fixed cut-offs because, besides risk, it considers **each customer's bill amount**.

**Sensitivity to the action's efficacy:**

| Efficacy | % contacted | Estimated net gain in the month |
|---|---|---|
| 15% | 2.2% | $420 |
| 20% | 4.7% | $1,356 |
| 30% | 9.5% | $4,310 |
| 40% | 15.1% | $9,203 |

Even in the pessimistic scenario the rule does not lose money: it automatically reduces the number of customers contacted.

## 7. What the model looks at

![](figures/feature_importance.png)

The most important factors are **payment history** (share of bills paid on time, severe late payments in the year, longest recent delay), followed by **recent support calls**, **autopay** and a **drop in data usage**. Every flagged customer comes with their **top three reasons**, for example:

> *only 10% of bills on time this year (+35.4 pp) · 4 severe late payments this year (+14.9 pp) · longest recent delay of 120 days (+9.2 pp)*

## 8. Risks and governance

| Risk | Mitigation |
|---|---|
| Change in the economic environment | Monthly monitoring of actual vs. predicted rate and AUC by snapshot; recalibrate when they drift. |
| Change in the customer mix | PSI of the score and features at every scoring run, alerting above 0.25. |
| Action efficacy different from the assumption | A/B test in the pilot; the rule adapts to the measured efficacy. |
| Contacting customers who would pay anyway | The model predicts risk, not the effect of the action. With A/B data, evaluate an *uplift* model. |
| Unequal treatment across groups | Region has negligible weight; a periodic bias review by region and plan is recommended. |
| Outdated customer data in older snapshots | Plan and autopay currently use their present value; in production, use the customer data history (value in force at each date). |
| Bills with no payment date | Treated as unpaid (open and, in the target, more than 30 days late); rule covered by a test. |

![](figures/monitoring_by_snapshot.png)

## 9. Next steps

1. **Pilot with A/B test (2 months):** measure real efficacy and actual gain.
2. **Automation:** monthly pipeline (PySpark → scoring → list for Collections), orchestrated.
3. **Monitoring dashboard:** PSI, actual vs. predicted rate and AUC by snapshot, with alerts.
4. **Retraining:** every 6 months, or when monitoring shows a drop in performance.

---

*Full technical documentation: notebook `late_payment_prediction.ipynb` and decision log `docs/decisions.md`.*
