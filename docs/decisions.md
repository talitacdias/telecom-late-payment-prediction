# Decision log

*A project by Talita Dias.*

Every important decision in the project, with the reasoning and what was left out. The format is inspired by *Architecture Decision Records*: short, tied to context, easy to review.

---

## D1. Unit of analysis: customer × monthly snapshot

**Decision.** Each row of the modeling table is a customer at a reference month (snapshot). Features use the previous 12 months; the target is the following month.

**Why.** This is how the model will be used: score the active customer base every month. Stacking snapshots provides more examples and enables out-of-time validation.

**Rejected alternative.** A single snapshot per customer. Simpler, but it prevents testing the model "in the future" and mixes periods.

---

## D2. Target: more than 30 days late on the following month's bill

**Why > 30 days.** Short delays (a few days) usually resolve themselves and do not justify action. Beyond 30 days, collection costs and financial losses start.

**Why the following month's bill (Jan), not the December one.** At the Dec 31 cutoff, the December bill has already been issued and is due on Jan 10. Since scoring runs after the month closes, only a few business days would remain to act. The January bill is due on Feb 10, giving ~6 weeks for the preventive action.

**Cost of this choice.** The horizon is longer, which tends to lower predictive power a bit. The December bill's outcome is left out: it is neither a feature (unknown at the cutoff) nor the target. A faster action would justify a second model for the December bill.

**Maturity.** The target is only known on the day after the 30th day past the due date. Example: November bill (due Dec 10) → target known from Jan 10. See D3.

**Watch out.** The target is derived from the bills themselves. The feature window ends at the snapshot month, and the test `test_target_comes_from_next_month_and_does_not_leak_into_features` ensures the target month's bill never enters the features.

---

## D3. Out-of-time validation, with one snapshot dropped

**Decision.** Train Dec/2024–Aug/2025 · validation Sep–Oct/2025 · test Dec/2025. The Nov/2025 snapshot is not used.

**Why.**
- A random split mixes past and future and hides changes in the environment. Here the late-payment rate rises from ~4.8% to ~6% at the end of 2025, and only out-of-time validation shows it.
- **Target maturity:** training happens in mid-Jan/2026. The Oct/2025 snapshot's target (November bill, due Dec 10) is known from Jan 10. The Nov/2025 snapshot's target (December bill, due Jan 10) only from Feb 10. Using it would mean using information that did not exist.

---

## D4. Cross-validation grouped by customer

**Decision.** `StratifiedGroupKFold` with `groups=customer_id` in the grid search.

**Why.** The same customer appears in up to 9 training snapshots. If they land in both the training and validation parts of a fold, the model "recognizes" them and the cross-validated AUC becomes optimistic.

---

## D5. Dropping redundant variables while keeping the one most related to the target (|r| > 0.75)

**Decision.** Logistic regression only. From each group of highly correlated variables, keep the one with the highest |correlation with the target|.

**Why.** 3-, 6- and 12-month windows of the same measure are nearly identical. With all of them in the model, coefficients were unstable and some flipped sign, and the customer explanation stopped making sense. The first version of the transformer kept the *first* variable in the list and dropped exactly the strongest ones; the current version keeps the one most related to the target.

**Accepted cost.** ~0.006 AUC on validation (0.750 dropping nothing vs. 0.744 with the removal). A deliberate trade: a little performance for stable coefficients and coherent explanations.

---

## D6. `support_calls_6m` and `support_calls_12m` left out of the model

**Why.** Together with `support_calls_3m`, the 12-month volume received a negative sign: the real effect is "called more than usual recently". In the customer explanation this became "few calls this year raises your risk". The measured cost was less than 0.001 AUC on validation.

---

## D7. Model selection: simplicity until proven otherwise

**Decision.** Logistic Regression is the default. Another model is selected only if the 95% interval of the AUC difference on validation (bootstrap with **customer resampling**, 300 draws) lies entirely above zero.

**Result.** Gradient Boosting: +0.0009 [−0.0040; +0.0059]; Random Forest: −0.0027 [−0.0086; +0.0034]. Both intervals include zero → **Logistic Regression stays**.

**Note.** Before the point-in-time fix (D12), Gradient Boosting looked consistently better (+0.0056). Part of that advantage came from the time leak.

**Why.** It avoids picking the model that won by sampling luck, and the rule is fixed before seeing the results. Resampling is done by customer because rows from the same customer are not independent.

---

## D8. `class_weight="balanced"` + calibration on validation

**Decision.** Train with balanced class weights (instead of SMOTE) and recalibrate probabilities with `CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")` on the validation snapshots.

**Why.**
- Balanced weights help models pay attention to the rare class without creating synthetic rows.
- However, they inflate probabilities: the mean prediction was 42% for a real rate of 5.9%. The business rule multiplies probabilities by dollars, so they must be real.
- Calibrating on the most recent snapshots adapts the model to the current environment (economic downturn).

**Alternative.** SMOTE is still available (`--smote`), always **inside** the pipeline.

---

## D9. Contact decision by expected gain, not an F1 threshold

**Decision.** Contact the customer if `P(late) × efficacy × loss − cost > 0`.

**Why.** F1 treats every error as equal and ignores amounts. The expected-gain rule uses the action cost and each customer's potential loss (bill amount), and it adapts automatically when assumptions change.

---

## D10. Substitution explanations instead of SHAP

**Decision.** For each variable, measure how much the probability changes when it is replaced by the typical value of the base.

**Why.** It works with any model, needs no extra dependencies and reports results in percentage points, a unit Collections understands.

**Limitation.** With correlated variables, each one shows only its "marginal" effect. SHAP splits the joint effect more fairly and is the next step for production.

---

## D11. pandas and PySpark with the same logic, verified by a test

**Why.** pandas is fast to develop with and runs on any machine; PySpark scales to the data lake. The parity test (run in CI, where Java is available) ensures the two implementations never drift apart.

---

## D12. Point-in-time payment features (as known on the cutoff date)

**Decision.** The raw table stores due dates and payment dates. For each snapshot, the cutoff date is the last day of the month. Payment features use the delay **observed up to the cutoff**:
- bill not due at the cutoff → no payment information;
- due and paid → actual delay;
- due and unpaid → **open**, with delay = cutoff − due date (the final delay is still unknown).

**Why.** The first version used each bill's *final* delay. The December snapshot "knew", for instance, that the November bill would end up 45 days late, something nobody knew on Dec 31. After the fix, test AUC went from 0.767 to 0.740: part of the earlier performance came from the leak. The fix even changed the selected model (D7).

**How it is checked.** `tests/test_feature_engineering.py` follows the same bill across three different cutoff dates and checks that the final delay never shows up early.

---

## D13. Financial gain presented as an estimate

**Decision.** Every $ value is labeled as **estimated**, with the assumptions next to it.

**Why.** The test target shows who actually paid late, but the effect of the action was never observed: nobody was contacted in the data. Efficacy, cost and loss are assumptions. Presenting the value as a measured result would promise something the project does not demonstrate. The way to measure it for real is an A/B test.

---

## D14. Assumption: customer data available with the value in force at each cutoff date

**Current state.** Plan, autopay and paperless billing enter with their **current value** in every snapshot. In the simulation these fields never change, so there is no leakage.

**Risk with real data.** If a customer enrolled in autopay *after* paying late, older snapshots would show them with autopay, and the model would learn a relationship that did not exist at the time.

**What to do with real data.** Use the customer data history (a table with start and end dates for each value) and take the value in force at each snapshot's cutoff date, just as payments already are (D12).

---

## D15. Simplified financial assumption: full loss of the bill

**Current state.** Once the delay passes 30 days, the math assumes **the whole bill** becomes a loss, plus the $45 collections cost (`LOSS_SHARE_OF_BILL = 1.0`).

**Why it is a simplification.** Many severely late bills end up being paid later, with interest. The real loss is the *expected loss on the balance* (probability of never paying × balance), a figure that would come from the credit team.

**Effect.** It tends to **overstate** the estimated gain (D13). The parameter is isolated in `config.py` precisely so it can be replaced by the real value.

---

## D16. Bills with no payment date

**Decision.** An empty payment date = a bill still unpaid when the data was extracted. At any cutoff it counts as **unpaid** (open, if already due). In the target it counts as **more than 30 days late**: since we only use snapshots whose target has matured (D3), a bill with no payment yet is already past 30 days.

**Why.** The first version did not handle this case: the bill counted as late but not as "open", and the target became 0. In the simulated data every bill has a payment date, so results do not change. With real data, the bug would distort both features and target. The test `test_bill_without_payment_date_counts_as_unpaid` covers it, and the Spark parity test includes unpaid bills.
