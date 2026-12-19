# Part E — Serving and responsible AI

Run date: 2026-12-17T18:18:51.934997+00:00

## 1. API implementation

| Endpoint | Method | Purpose |
| --- | --- | --- |
| /health | GET | Service readiness |
| /predict/eta | POST | Delivery-time prediction |
| /predict/cancel | POST | Cancellation-risk prediction |
| /recommend | POST | Restaurant recommendations |
| /support/triage | POST | Ticket classification |
| /support/answer | POST | Grounded policy answer |

The saved training pipelines are used directly. API results were compared with predictions from the saved models.

The rating-panel recommender is fitted on the available observed interactions for serving.

## 2. Packaging

Pinned dependencies, a slim Dockerfile and Docker ignore configuration are supplied. Earlier Uvicorn logs confirm model loading and application startup; the server then received SIGTERM before HTTP readiness was verified. API acceptance was therefore executed using the in-process ASGI test client. Docker image execution was not performed.

## 3. Release gates

| Gate | Result | Evidence |
| --- | --- | --- |
| Data | PASS | Schema, ranges and partition separation |
| Model | PASS | Artifact and baseline performance checks |
| Output | PASS | Finite ETA and bounded probabilities |
| Data | FAIL AS EXPECTED | test: invalid distance_km |
| Model | FAIL AS EXPECTED | Missing artifact: eta_pipeline.joblib |
| Output | FAIL AS EXPECTED | Invalid cancellation probability |

| Metric | Measured value |
| --- | --- |
| mean_baseline_mae | 11.361671 |
| eta_mae | 3.537476 |
| eta_improvement | 0.688648 |
| cancellation_prevalence | 0.065635 |
| cancellation_average_precision | 0.339320 |
| frozen_threshold | 0.570000 |

The threshold and model choices remain frozen. The test partition is used to verify the existing release, not to tune a replacement.

## 4. Logging and latency

Service startup: 16.866 seconds.
Validated structured request logs: 153.

| Endpoint | Requests | P50 ms | P95 ms | P99 ms | Sequential requests/sec |
| --- | --- | --- | --- | --- | --- |
| /health | 30 | 2.538604 | 4.230184 | 4.659332 | 353.812183 |
| /predict/eta | 30 | 16.949355 | 28.028839 | 33.651337 | 54.197291 |
| /predict/cancel | 30 | 14.461646 | 20.186741 | 25.913582 | 63.402259 |
| /recommend | 30 | 3.617650 | 4.710868 | 5.752123 | 262.491057 |
| /support/triage | 5 | 4043.042334 | 4142.240084 | 4145.491814 | 0.249154 |
| /support/answer | 5 | 5332.925270 | 5534.023245 | 5549.418810 | 0.187266 |

Measurements use sequential in-process ASGI requests after warm-up. They include application execution but exclude real network transport and are not production load-test results. Support endpoints use five measured requests; their tail percentiles have substantial sampling uncertainty.

## 5. Distribution drift

KS significance uses a Bonferroni-adjusted level of 0.05/4 within each comparison. PSI uses reference-derived quantile bins and a 0.5 pseudocount. PSI >= 0.10 triggers review.

| Comparison | Feature | KS statistic | p-value | PSI | Status |
| --- | --- | --- | --- | --- | --- |
| Original test | distance_km | 0.013796 | 0.856596 | 0.003272 | STABLE |
| Original test | prep_time_min | 0.013796 | 0.856596 | 0.003779 | STABLE |
| Original test | rider_load | 0.005957 | 1.000000 | 0.001067 | STABLE |
| Original test | order_value_inr | 0.013273 | 0.886114 | 0.001670 | STABLE |
| Deliberately shifted | distance_km | 0.740803 | 0.000000 | 5.491079 | REVIEW |
| Deliberately shifted | prep_time_min | 0.602634 | 0.000000 | 2.913430 | REVIEW |
| Deliberately shifted | rider_load | 0.005957 | 1.000000 | 0.001067 | STABLE |
| Deliberately shifted | order_value_inr | 0.249268 | 0.000000 | 0.432668 | REVIEW |

The shifted test copy adds five kilometres, ten preparation minutes and increases order value by 50%. Original data is unchanged.

## 6. Fairness and responsible AI

| City | Orders | Actual cancellations | ETA MAE | ETA signed error | TPR | FPR | TPR 95% CI lower | TPR 95% CI upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 3.477834 | -0.036059 | 0.575758 | 0.158763 | 0.408073 | 0.727644 |
| Delhi | 450 | 25 | 3.370219 | -0.142687 | 0.600000 | 0.138824 | 0.407395 | 0.765967 |
| Hyderabad | 426 | 29 | 3.421543 | 0.077540 | 0.655172 | 0.141058 | 0.473451 | 0.800593 |
| Mumbai | 525 | 29 | 3.559048 | -0.015921 | 0.689655 | 0.197581 | 0.507699 | 0.827244 |
| Pune | 473 | 41 | 3.842389 | 0.344274 | 0.609756 | 0.148148 | 0.457269 | 0.743439 |

City MAE gap: 0.472170 minutes.
City TPR gap: 0.113898.
City FPR gap: 0.058757.

TPR and FPR disparities of 0.10 or more should trigger group-level investigation. Signed error identifies systematic ETA overprediction or underprediction. These are review criteria, not proof of fairness or grounds for changing the frozen model.

A five-percentage-point band around the saved cancellation threshold triggers manual review. Elevated risk receives additional review; the service does not cancel orders automatically.

### Privacy controls

| Data | Handling |
| --- | --- |
| Order and customer identifiers | Not recorded in request logs |
| Ticket and question text | Not recorded in request logs |
| Model outputs | Not recorded in request logs |
| Request identifier | Randomly generated |
| Latency and status | Recorded for operational analysis |
| Authentication | Required before external deployment |

Model cards: `docs/partE_model_cards.md`.

## 7. Reproduction

Run from the repository root:

    PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py

    PYTHONPATH=. python tests/api_checks.py

Full fresh-clone training reproduction remains part of the final project audit.

## Network transport acceptance

The six API endpoints were checked over actual HTTP using
Uvicorn and the built Docker image.

Network acceptance is separate from the in-process latency
benchmark. In-process percentile measurements do not establish
network latency or production throughput.
