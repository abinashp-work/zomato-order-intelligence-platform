# Part E — Serving and responsible AI

## 1. API

| Method | Endpoint | Contract |
| --- | --- | --- |
| GET | / | Welcome |
| GET | /health | {"status": "ok"} |
| GET | /info | Model names, versions and features |
| POST | /predict/eta | Delivery minutes and model version |
| POST | /predict/cancel-risk | Probability, flag, threshold and version |
| POST | /support/ask | Grounded answer and guardrail decisions |

The trained pipelines call the original build_features transformer with frozen training frequencies. Recommendations and ticket triage remain additional service interfaces.

Independent API assertions: `PYTHONPATH=. python tests/api_checks.py`.

## 2. Packaging

Pinned dependencies, CPU PyTorch, slim Python image and ignored runtime artifacts. Network and container evidence is recorded in docs/verification_log.md.

## 3. Release gates

| Metric | Value |
| --- | --- |
| baseline_rmse | 14.749624 |
| eta_rmse | 4.920069 |
| eta_improvement | 0.666428 |
| eta_mae | 3.536703 |
| cancel_prevalence | 0.065635 |
| cancel_average_precision | 0.340059 |
| cancel_threshold | 0.570000 |

The data gate verifies the exact 20 engineered inputs, finite imputed values, binary target, non-constant features and minority share. The 5% minimum is configurable because naturally rarer events may require a lower threshold and different validation.

The positive and deliberately failing executions are recorded in the verification log. No held-out data was used to retune the models.

## 4. Monitoring

| Endpoint | Requests | P50 ms | P95 ms | P99 ms |
| --- | --- | --- | --- | --- |
| /predict/eta | 100 | 17.946934 | 29.977524 | 35.650484 |
| /predict/cancel-risk | 100 | 18.243902 | 28.232202 | 44.706703 |
| Combined | 200 | 18.223225 | 29.393240 | 44.706703 |

| Monitoring metric | Value |
| --- | --- |
| total_predictions | 200 |
| total_errors | 0 |
| last_100_flag_share | 0.210000 |
| rolling_flag_count | 100 |
| latency_sample_count | 200 |
| p50_ms | 15.230918 |
| p95_ms | 23.280950 |
| p99_ms | 39.609788 |

The benchmark contains 200 sequential in-process TestClient prediction requests, not external network or production load. P99 captures slow requests that an average can hide.

ETA confidence is an empirical validation RMSE-derived lower-bound proxy for the fraction of errors within ten minutes; it is not an individual confidence interval. Cancellation confidence is the uncalibrated score of the selected class.

## 5. Distribution drift

| Comparison | Input | Bins | KS | p-value | PSI | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Original test | items | 6 | 0.008048 | 0.999620 | 0.000744 | no drift |
| Original test | order_value_inr | 10 | 0.013273 | 0.886114 | 0.001676 | no drift |
| Original test | distance_km | 10 | 0.014177 | 0.847073 | 0.003085 | no drift |
| Original test | prep_time_min | 10 | 0.014361 | 0.832381 | 0.002971 | no drift |
| Original test | rider_load | 5 | 0.004769 | 1.000000 | 0.000899 | no drift |
| Original test | promo_used | 1 | 0.008048 | 0.999620 | 0.000000 | no drift |
| Original test | weather | 4 | N/A | N/A | 0.000682 | no drift |
| Shifted test | items | 6 | 0.008048 | 0.999620 | 0.000744 | no drift |
| Shifted test | order_value_inr | 10 | 0.013273 | 0.886114 | 0.001676 | no drift |
| Shifted test | distance_km | 10 | 0.617845 | 0.000000 | 4.893891 | significant drift |
| Shifted test | prep_time_min | 10 | 0.014361 | 0.832381 | 0.002971 | no drift |
| Shifted test | rider_load | 5 | 0.004769 | 1.000000 | 0.000899 | no drift |
| Shifted test | promo_used | 1 | 0.008048 | 0.999620 | 0.000000 | no drift |
| Shifted test | weather | 4 | N/A | N/A | 0.232559 | significant drift |

Heavy-rain rows: 184 before shift, 598 after shift, out of 2392 rows.

Reference data is the raw training partition. Missing numeric values are excluded. Duplicate quantile edges are removed. Empty-bin shares receive 1e-4 smoothing and are renormalised.

Weather counts:

| Category | Training | Original test |
| --- | --- | --- |
| clear | 6566 | 1670 |
| rain | 2053 | 492 |
| heavy_rain | 756 | 184 |
| missing | 193 | 46 |

Investigate significant PSI above 0.2 and repeated monitoring-range changes before initiating retraining. Retrain only after validation on newly collected data and repeat every release gate.

## 6. Responsible AI

### City fairness

| City | Orders | Positives | Selection | TPR | FPR | Precision | ETA MAE | ETA RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.185328 | 0.575758 | 0.158763 | 0.197917 | 3.477388 | 4.628102 |
| Delhi | 450 | 25 | 0.164444 | 0.600000 | 0.138824 | 0.202703 | 3.370219 | 4.740012 |
| Hyderabad | 426 | 29 | 0.176056 | 0.655172 | 0.141058 | 0.253333 | 3.420457 | 4.934164 |
| Mumbai | 525 | 29 | 0.224762 | 0.689655 | 0.197581 | 0.169492 | 3.557727 | 4.821524 |
| Pune | 473 | 41 | 0.188161 | 0.609756 | 0.148148 | 0.280899 | 3.841411 | 5.463996 |

| Measure | Value |
| --- | --- |
| demographic_parity_difference | 0.060317 |
| equal_opportunity_difference | 0.113898 |
| minimum_to_maximum_selection_ratio | 0.731638 |
| selection_ratio_review | True |

A minimum-to-maximum selection ratio below 0.80 triggers review. Small positive counts make individual city estimates uncertain. A mitigation is to audit interventions and test recalibration on new validation data; improved parity may change detection and cost.

### Privacy classification

| Generated file | Field | Classification | Reason |
| --- | --- | --- | --- |
| restaurants.csv | restaurant_id | Direct identifier | Entity-level identifier; omit from logs |
| restaurants.csv | cuisine | Non-identifying | Synthetic attribute or operational information |
| restaurants.csv | rating | Non-identifying | Synthetic attribute or operational information |
| restaurants.csv | avg_prep_min | Non-identifying | Synthetic attribute or operational information |
| restaurants.csv | price_tier | Non-identifying | Synthetic attribute or operational information |
| customers.csv | customer_id | Direct identifier | Entity-level identifier; omit from logs |
| customers.csv | city | Quasi-identifier | May reveal identity or behaviour in combination |
| customers.csv | monthly_orders | Quasi-identifier | May reveal identity or behaviour in combination |
| customers.csv | avg_order_value_inr | Quasi-identifier | May reveal identity or behaviour in combination |
| customers.csv | promo_share | Quasi-identifier | May reveal identity or behaviour in combination |
| customers.csv | late_night_share | Quasi-identifier | May reveal identity or behaviour in combination |
| orders.csv | order_id | Direct identifier | Entity-level identifier; omit from logs |
| orders.csv | customer_id | Direct identifier | Entity-level identifier; omit from logs |
| orders.csv | restaurant_id | Direct identifier | Entity-level identifier; omit from logs |
| orders.csv | order_ts | Quasi-identifier | May reveal identity or behaviour in combination |
| orders.csv | city | Quasi-identifier | May reveal identity or behaviour in combination |
| orders.csv | items | Non-identifying | Synthetic attribute or operational information |
| orders.csv | order_value_inr | Quasi-identifier | May reveal identity or behaviour in combination |
| orders.csv | distance_km | Quasi-identifier | May reveal identity or behaviour in combination |
| orders.csv | prep_time_min | Non-identifying | Synthetic attribute or operational information |
| orders.csv | rider_load | Non-identifying | Synthetic attribute or operational information |
| orders.csv | weather | Non-identifying | Synthetic attribute or operational information |
| orders.csv | payment_mode | Quasi-identifier | May reveal identity or behaviour in combination |
| orders.csv | promo_used | Non-identifying | Synthetic attribute or operational information |
| orders.csv | delivery_time_min | Non-identifying | Synthetic attribute or operational information |
| orders.csv | cancelled | Non-identifying | Synthetic attribute or operational information |
| orders.csv | refund_issued | Non-identifying | Synthetic attribute or operational information |
| anomaly_truth.csv | order_id | Direct identifier | Entity-level identifier; omit from logs |
| interactions.csv | user_id | Direct identifier | Entity-level identifier; omit from logs |
| interactions.csv | restaurant_id | Direct identifier | Entity-level identifier; omit from logs |
| interactions.csv | rating | Non-identifying | Synthetic attribute or operational information |
| tickets.csv | ticket_id | Direct identifier | Entity-level identifier; omit from logs |
| tickets.csv | text | Quasi-identifier | May reveal identity or behaviour in combination |
| tickets.csv | category | Non-identifying | Synthetic attribute or operational information |
| help_center.json | doc_id | Non-identifying | Synthetic attribute or operational information |
| help_center.json | text | Quasi-identifier | May reveal identity or behaviour in combination |
| golden_set.json | expected_doc_id | Non-identifying | Synthetic attribute or operational information |
| golden_set.json | question | Quasi-identifier | May reveal identity or behaviour in combination |

Pseudonymisation replaces identifiers with reversible or linkable surrogates. Anonymisation removes reasonable means of identifying individuals. Prediction logs store neither raw identifiers nor text.

### Human oversight

Confirmation threshold: 0.57. Human-call threshold: 0.73.

| Action | Test orders | Actual cancellations | Orders per 1000 | Cost implication |
| --- | --- | --- | --- | --- |
| No action | 1940 | 59 | 811.036789 | No intervention |
| Proactive confirmation | 255 | 35 | 106.605351 | Message and confirmation costs require measurement |
| Human support call | 197 | 63 | 82.357860 | Staff time and customer impact require measurement |

Both boundaries derive from the frozen Part B training OOF cost sweep. The higher boundary requires at least 30% OOF precision and selects the lowest recorded cost among eligible thresholds. The 30% rule is a documented operational assumption.

The original loss assigns INR 120 to false negatives and INR 15 to false positives. Intervention efficacy and staff/message costs are not observed, so net intervention savings are not claimed.

### Model documentation

`docs/model_card_eta.md` and `docs/model_card_cancel_risk.md`.

## 7. Reproduction

`PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py`.
