# Zomato Order Intelligence Platform

Delivery-time estimation, cancellation-risk prediction,
customer intelligence and policy-grounded customer support.

**Author:** Abinash Panda

**Project reference:** CAPSTONE-01

**Status:** Parts A-E implemented. Final independent reproduction,
deployment verification and submission audit remain pending.

This academic project uses instructor-provided synthetic data.
It is independent of Zomato and is not a production service.

## 1. Assessment scope

| Part | Component | Marks |
| --- | --- | ---: |
| A | Data foundation | 10 |
| B1 | ETA regression | 18 |
| B2 | Cancellation risk | 16 |
| B3 | Neural challenger | 8 |
| C | Customer intelligence | 12 |
| D | Support assistant | 20 |
| E | Serving and responsible AI | 16 |
| | Total | 100 |

Marks are assessment weights, not awarded grades.

## 2. Repository structure

    data/          Generator, datasets and partitions
    src/           Cleaning, features and model implementations
    scripts/       Part A-E reproduction entry points
    models/        Fitted model artifacts
    experiments/   Recorded experiment results
    reports/       Assessment evidence
    prompts/       Support and evaluation prompts
    app/           Serving and support application
    guardrails/    Input and output controls
    mlops/         Quality gates and monitoring
    tests/         Regression and API assertions
    docs/          Architecture, decisions and verification

## 3. System architecture

    Synthetic datasets
           |
    Cleaning and fixed partitions
           |
    Training-only statistics and features
           |
    Saved predictive pipelines
           |
           +------ FastAPI service ------+
           |                             |
    Rating-panel recommender       Support assistant
                                         |
                              Policy retrieval and guards
           |
    Validated outputs, latency, drift and fairness

Detailed architecture: docs/system_architecture.md.

## 4. Verified dataset contract

### Dataset inventory

| File | Records |
|---|---:|
| restaurants.csv | 240 |
| customers.csv | 1800 |
| orders.csv | 12400 |
| anomaly_truth.csv | 120 |
| interactions.csv | 19694 |
| tickets.csv | 600 |
| help_center.json | 18 |
| golden_set.json | 16 |

### Data dictionary and supporting schemas

All datasets are synthetic. The original generator retains seed 2026; analytical scripts use seed 42.

| Column | Type | Meaning | Validation / usage |
| --- | --- | --- | --- |
| order_id | Integer | Unique order identifier after cleaning | Identifier; not a predictive feature |
| customer_id | Integer | Foreign key to customers.csv | 1 to 1800 in the generated data |
| restaurant_id | Integer | Foreign key to restaurants.csv | 1 to 240 |
| order_ts | Text / datetime | Order timestamp in two explicit source formats | 2026-01-01 through 2026-04-30 |
| city | Categorical | Order city | Five canonical cities after normalisation |
| items | Integer | Number of ordered items | At least 1 after cleaning; anomalies retained |
| order_value_inr | Float | Basket value in Indian rupees | Parse INR strings; retain extreme baskets |
| distance_km | Float | Restaurant-to-customer distance | Positive when observed; may be missing |
| prep_time_min | Float | Preparation time in minutes | Positive when observed; may be missing |
| rider_load | Integer | Orders already assigned to the rider | Non-negative when observed; may be missing |
| weather | Categorical | Weather conditions | clear, rain, heavy_rain; NA becomes missing |
| payment_mode | Categorical | Payment method | upi, card, cod, wallet |
| promo_used | Binary | Whether a promotion was applied | 0 or 1 |
| delivery_time_min | Float | Observed delivery duration | Positive; ETA regression target |
| cancelled | Binary | Observed cancellation outcome | 0 or 1; classification target |
| refund_issued | Binary | Post-outcome refund indicator | 0 or 1; excluded as target leakage |

| File | Fields | Data contract |
| --- | --- | --- |
| restaurants.csv | restaurant_id, cuisine, rating, avg_prep_min, price_tier | 240 restaurants; price tier 1-3 |
| customers.csv | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share | 1800 customers; behavioural shares between zero and one |
| interactions.csv | user_id, restaurant_id, rating | Separate 3000-by-80 rating panel; ratings 1-5; user_id is not customer_id |
| tickets.csv | ticket_id, text, category | 600 synthetic support tickets in six prescribed categories |
| help_center.json | doc_id, text | 18 synthetic support policies |
| golden_set.json | question, expected_doc_id | 16 retrieval evaluation questions |
| anomaly_truth.csv | order_id | 120 injected anomaly identifiers; evaluation only |
| train.csv, test.csv | Cleaned order fields and is_value_outlier | 80/20 split stratified on cancelled; retain missing values |
| train_imputed.csv, test_imputed.csv | Same partition fields after imputation | Numeric medians and weather mode from training only |

The source timestamp formats are `%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`. Customer identifiers and recommendation-panel user identifiers are separate populations.

## Part A — Data foundation execution

The raw orders are cleaned using the prescribed four-step sequence
and partitioned using an 80/20 stratified split with seed 42.

| Artifact | Records |
|---|---:|
| data/train.csv | 9,568 |
| data/test.csv | 2,392 |
| data/train_imputed.csv | 9,568 |
| data/test_imputed.csv | 2,392 |

Reproduction commands, executed from the repository root:

    PYTHONPATH=. python -m unittest discover -s tests -p test_cleaning.py -v
    PYTHONPATH=. python scripts/partA_clean_and_audit.py

The implementation preserves raw source files. Outlier fences and
imputation values are fitted on training data only. The original
partitions retain missing values for the Part B pipelines.

See reports/partA_data_audit.md for the cleaning log, statistical
analysis, relational checks and independent NumPy verification.

## Part B — Predictive modelling

| Predictive component | Selected implementation |
|---|---|
| ETA | ElasticNet |
| ETA held-out RMSE | 4.920069 minutes |
| ETA held-out MAE | 3.536703 minutes |
| ETA RMSE reduction | 66.6428% |
| Cancellation classifier | Weighted XGBoost |
| Cancellation held-out PR-AUC | 0.340059 |
| Cancellation operating threshold | 0.57 |
| Cancellation cost per 1000 orders | INR 5179.77 |
| Neural challenger held-out PR-AUC | 0.267695 |
| Neural challenger cost per 1000 orders | INR 5938.55 |
| ETA experiment records | 80 |
| Historical Part B regression tests | 17 passed |

The two original audit defects were resolved through targeted
verification. All four model checksums were preserved.

The neural challenger is retained for comparative evaluation.
Weighted XGBoost is the selected cancellation-serving model.

The neural challenger remains comparative evidence.
Weighted XGBoost is the selected cancellation-serving model.

## Part C — Customer intelligence execution

Part C implements behavioural customer segmentation, basket
anomaly detection and item-based collaborative filtering.

Reproduction command:

    PYTHONPATH=. python scripts/partC_customer_intelligence.py

| Measure | Result |
|---|---|
| Selected customer segments | 3 |
| PCA components retaining 95% variance | 3 |
| Preferred anomaly detector | Z-score |
| Recommendation matrix sparsity | 91.794167% |
| Global-mean rating RMSE | 1.17510476 |
| Item-based rating RMSE | 1.00545019 |
| Relative recommendation RMSE improvement | 14.437399% |

The report is reports/partC_customer_intelligence.md.

Recommendation similarity and user means are fitted on training
ratings for held-out evaluation. The final recommendation lists
are generated from a separate full-data refit.

Part C does not modify the Part A partitions or Part B models.

Regression tests:

    PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py' -v

Result: 24 tests passed.

The anomaly detector achieved F1=1.0 on injected synthetic cases.
This does not establish real-world anomaly detection performance.

## Part D — Support assistant

The backend configuration and model revisions are recorded in
app/support_config.json.

- Language model: Qwen2.5-0.5B-Instruct.
- Embedding model: all-MiniLM-L6-v2.
- Re-ranking model: ms-marco-MiniLM-L6-v2.
- Retrieval: dense, BM25, hybrid RRF and re-ranked.
- Selected retriever: re-ranked.
- Original similarity threshold: 0.30.
- Additional relevance decision: frozen logistic model.
- Existing input controls and output masking remain active.

| Metric | Result |
| --- | ---: |
| Zero-shot triage | 52% |
| Few-shot triage | 72% |
| Correct supported answers | 14/16 |
| Incorrect answers | 0 |
| False refusals | 2 |
| Unsupported questions refused | 8/8 |
| Human assessment | 4.0/5 |

The golden-question evaluation is retrospective. Two supported
questions were incorrectly refused. Independent generalisation
has not been established.

## Part E — Serving and responsible AI

| Method | Endpoint |
| --- | --- |
| GET | /health |
| POST | /predict/eta |
| POST | /predict/cancel |
| POST | /recommend |
| POST | /support/triage |
| POST | /support/answer |

The six interfaces passed in-process ASGI acceptance.

| Metric | Part E replay |
| --- | ---: |
| Baseline ETA MAE | 11.361671 minutes |
| ETA MAE | 3.537476 minutes |
| ETA improvement | 68.8648% |
| Cancellation average precision | 0.339320 |
| Cancellation threshold | 0.57 |
| Regression tests | 54 passed |
| Validated request logs | 153 |
| Protected analytical artifacts | 47/47 |

The original Part B metrics and the Part E replay are reported
separately. Small numerical differences require final reproduction
reconciliation.

### Latency

| Endpoint | P50 ms | P95 ms | P99 ms |
| --- | ---: | ---: | ---: |
| /health | 2.54 | 4.23 | 4.66 |
| /predict/eta | 16.95 | 28.03 | 33.65 |
| /predict/cancel | 14.46 | 20.19 | 25.91 |
| /recommend | 3.62 | 4.71 | 5.75 |
| /support/triage | 4043.04 | 4142.24 | 4145.49 |
| /support/answer | 5332.93 | 5534.02 | 5549.42 |

These measurements exclude network transport. The support
endpoints have only five measured requests each.

The data, model and output gates passed, and three deliberately
invalid cases were detected. KS and PSI identified deliberate
distribution shifts. Fairness results and human-oversight
requirements are recorded in the Part E report.

Model cards: docs/partE_model_cards.md.

## 5. Environment setup

The verified environment uses Python 3.12.3 and CPU-only PyTorch.

    python3.12 -m venv .venv
    source .venv/bin/activate

    torch_pin=$(grep '^torch==' requirements.txt)
    python -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps "$torch_pin"
    python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
    python -m pip check

Configured public support-model files must be available locally
or downloaded into the model cache during setup.

## 6. Full reproduction

Use a separate fresh checkout because the analytical scripts
regenerate their corresponding outputs.

    export PYTHONPATH=.
    export OMP_NUM_THREADS=2
    export MKL_NUM_THREADS=2
    export OPENBLAS_NUM_THREADS=2

    python data/generate_data.py
    python scripts/partA_clean_and_audit.py
    python scripts/partB_eta.py
    python scripts/partB_cancel.py
    python scripts/partB_neural.py
    python scripts/partC_customer_intelligence.py
    python scripts/partD_build_index.py
    python scripts/partD_answerability.py
    python scripts/partD_support_assistant.py --human-review
    python -m unittest discover -s tests -p 'test_*.py' -v
    python tests/api_checks.py
    python scripts/partE_serving_and_responsible_ai.py

Human assessment must be supplied or confirmed by the author.

The historical review_parts_abc.py script uses its original
checkpoint-specific dependency contract.

## 7. Runtime

    PYTHONPATH=. python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log

In another terminal:

    curl http://127.0.0.1:8000/health

Uvicorn startup was observed, but SIGTERM interrupted network
verification. In-process API acceptance subsequently passed.

Docker packaging is supplied:

    docker build -t order-intelligence .
    docker run --rm -p 127.0.0.1:8000:8000 order-intelligence

The Docker build and execution remain unverified.

## 8. Assessment reports

- reports/partA_data_audit.md
- reports/partB_eta_model.md
- reports/partB_cancel_risk.md
- reports/partB_neural_challenger.md
- reports/partC_customer_intelligence.md
- reports/partD_support_assistant.md
- reports/partE_serving_and_responsible_ai.md

Additional documentation includes the model cards, verification
log, architecture and submission readiness register.

## 9. Remaining verification

- Complete fresh-clone reproduction.
- Standalone API and network runtime verification.
- Docker verification or documented permitted fallback.
- Final security, history and repository visibility inspection.

The existing Git history will be retained without backdating.
The project is not intended for external production deployment.

## Complete reproduction

Use a separate checkout with Python 3.12 and a CPU environment.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
    python -m pip check
    export PYTHONPATH=.
    export PYTHONHASHSEED=42
    export OMP_NUM_THREADS=2
    export MKL_NUM_THREADS=2
    export OPENBLAS_NUM_THREADS=2

    python data/generate_data.py
    python scripts/partA_clean_and_audit.py
    python scripts/partB_eta.py
    python scripts/partB_cancel.py
    python scripts/partB_neural.py
    python scripts/partC_customer_intelligence.py
    python scripts/partD_build_index.py
    python scripts/partD_answerability.py
    python scripts/partD_support_assistant.py
    python scripts/partE_serving_and_responsible_ai.py
    python -m unittest discover -s tests -p 'test_*.py' -v
    python tests/api_checks.py
    python scripts/partE_verify_transport.py uvicorn
    docker build -t order-intelligence .
    REPRO_IMAGE=order-intelligence python scripts/partE_verify_transport.py docker

The four required predictive artifacts remain in `models/`.
The additional support relevance parameters are stored in
`app/answerability_parameters.json`.

The independent reproduction established numerical agreement
with the published analytical artifacts. Runtime measurements
vary with machine load. See `docs/reproduction_report.md`.
The support benchmark is retrospective and retains two false
refusals. Existing human grades must not be replaced by
automatically assigned scores.
