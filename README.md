# Zomato Order Intelligence Platform

An academic machine learning engineering project focused on
delivery-time estimation, cancellation-risk prediction, customer
behaviour analysis and policy-grounded customer support.

- **Author:** Abinash Panda
- **Project reference:** CAPSTONE-01
- **Development period:** December 2026
- **Status:** Under development

## 1. Background

Food delivery platforms generate transactional and operational
data that can be used to improve delivery planning, identify
potential cancellations, understand customer behaviour and
support customer service operations.

This project examines these problems through a reproducible
machine learning workflow, beginning with raw data validation
and ending with model serving, operational monitoring and
responsible AI evaluation.

The implementation uses instructor-provided synthetic data.
It is an independent academic exercise and is not affiliated
with Zomato.

## 2. Scope

The project is organised into five assessment components.

| Part | Description | Marks |
|:-----|:------------|------:|
| A | Data preparation and statistical audit | 10 |
| B1 | Delivery-time regression | 18 |
| B2 | Cancellation-risk classification | 16 |
| B3 | Neural-network challenger | 8 |
| C | Segmentation, anomaly detection and recommendation | 12 |
| D | Customer support assistant and retrieval | 20 |
| E | Model serving, MLOps and responsible AI | 16 |
| | Total | 100 |

### Data foundation

Validate the generated datasets, resolve inconsistencies,
document cleaning decisions and establish reproducible
training and test partitions.

### Predictive modelling

Develop and evaluate regression models for delivery-time
estimation and classification models for cancellation risk.
Compare conventional machine learning approaches with a
neural-network challenger.

### Customer intelligence

Investigate customer segments, identify abnormal observations
and implement an item-based restaurant recommendation method.

### Customer support

Evaluate ticket classification and information retrieval.
Develop a support assistant that produces answers grounded
in the supplied policy documents, with appropriate refusal
and output-validation mechanisms.

### Model serving

Expose the required functionality through FastAPI. Establish
automated checks, model release criteria, latency monitoring,
drift assessment and fairness evaluation.

## 3. System design

The proposed architecture separates data preparation,
model development and application serving.

    Synthetic datasets
           |
    Validation and cleaning
           |
    Training and test partitions
           |
    Feature engineering
           |
    Predictive models -------- Customer intelligence
           |                           |
           +-------------+-------------+
                         |
                    Serving layer
                         |
                  Operational checks

    Support tickets + Policy documents
                         |
              Classification and retrieval
                         |
                Grounded response generation
                         |
                   Guardrail checks
                         |
                    Serving layer

The design is subject to revision as the implementation
and evaluation results become available.

## 4. Technical approach

| Area | Planned methods and libraries |
|:-----|:-----------------------------|
| Data processing | Python, NumPy, pandas |
| Statistical analysis | SciPy, NumPy |
| Regression | Linear, Ridge, Lasso, ElasticNet, kNN, Random Forest, XGBoost |
| Classification | scikit-learn, imbalanced-learn |
| Model interpretation | SHAP |
| Neural networks | PyTorch, CPU execution |
| Segmentation | K-Means, PCA |
| Anomaly detection | Z-score, IQR, Isolation Forest |
| Recommendation | Mean-centred cosine similarity |
| Information retrieval | Dense embeddings, BM25, reciprocal rank fusion |
| Retrieval storage | ChromaDB |
| Response generation | Small language model or permitted deterministic fallback |
| Application serving | FastAPI, Uvicorn |
| Packaging | Docker |
| Version control | Git and GitHub |

The final dependency versions will be recorded in
requirements.txt after installation and verification.

## 5. Repository organisation

    .
    |-- data/
    |   `-- splits/
    |-- src/
    |-- scripts/
    |-- models/
    |-- reports/
    |-- experiments/
    |-- prompts/
    |-- app/
    |-- guardrails/
    |-- mlops/
    |-- tests/
    |-- docs/
    |   `-- model_cards/
    |-- README.md
    |-- .gitignore
    `-- .dockerignore

| Directory | Responsibility |
|:----------|:---------------|
| data | Original generator, datasets and data partitions |
| src | Reusable cleaning and feature engineering modules |
| scripts | Executable analysis and training programs |
| models | Saved model artifacts |
| reports | Technical findings and assessment reports |
| experiments | Experiment configurations and results |
| prompts | Prompt definitions and evaluation inputs |
| app | API implementation and request handling |
| guardrails | Input validation and response safety checks |
| mlops | Release checks, monitoring and drift evaluation |
| tests | Automated functional and integration checks |
| docs | Verification records and model documentation |

Directories are initially retained using placeholder files.
Implementation files will be introduced as each component
is developed.

## 6. Development environment

Development is performed in GitHub Codespaces using the
browser-based Visual Studio Code editor.

The following configuration was recorded during the
infrastructure audit on 15 December 2026.

| Parameter | Configuration |
|:----------|:--------------|
| Operating system | Ubuntu 24.04.5 LTS |
| Kernel | 6.8.0-1070-azure |
| Architecture | x86_64 |
| CPU | 2 cores |
| Total memory | 7.8 GiB |
| Available memory at inspection | 5.9 GiB |
| Filesystem capacity | 32 GiB |
| Available storage at inspection | 19 GiB |
| Selected Python interpreter | 3.12.3 |
| Git | 2.56.0 |
| GitHub CLI | 2.103.3 |
| Docker CLI | 29.9.2-2 |
| Primary branch | main |

Python 3.12 has been selected to satisfy the assessment
requirements and maintain compatibility with the intended
scientific computing libraries.

Docker runtime verification remains pending.

Memory and storage figures represent the initial inspection
and may change during development.

## 7. Data inventory

The following datasets are specified in the project brief.

| Dataset | Description | Expected records |
|:--------|:------------|-----------------:|
| orders.csv | Raw order transactions | 12,400 |
| customers.csv | Customer behaviour records | 1,800 |
| restaurants | Restaurant reference data | To verify |
| tickets.csv | Customer support tickets | 600 |
| interactions | Customer-restaurant rating data | To verify |
| anomaly_truth | Injected anomaly identifiers | 120 |
| help_center | Customer support policies | 18 |
| golden_set | Retrieval evaluation questions | 16 |

Record counts are taken from the project brief and have not
yet been independently verified against generated files.

A column-level data dictionary will be maintained after
the original generator has been executed.

The dictionary will cover variable definitions, data types,
units, missing-value conventions, valid ranges, target
variables and potential leakage features.

## 8. Reproducibility

The original dataset generator will be retained without
modification, including its random seed of 2026.

Project scripts will use random seed 42. Where stochastic
libraries are involved, their respective random-state
parameters will also be configured.

The implementation will maintain the following:

- Pinned Python dependencies.
- Version-controlled source code and configuration.
- Reproducible data preparation and evaluation scripts.
- Saved training and test partitions.
- Recorded experiment parameters and measured results.
- Required model artifacts and technical reports.

Final reproduction commands will be documented after the
corresponding scripts have been implemented and tested.

### Initial environment setup

Install the Python virtual environment package on Ubuntu
if it is not already available.

    sudo apt-get update
    sudo apt-get install -y python3.12-venv
    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m pip check
    python scripts/verify_environment.py

These commands reproduce the initial development environment.
Assessment execution commands will be documented separately.

## 9. Experimental methodology

Data cleaning and model development will follow a
train-validation-test separation.

Statistical transformations, imputers, feature selection
and outlier thresholds will be fitted using training data.

Validation data will be used for model selection,
hyperparameter optimisation, early stopping where permitted
and classification-threshold selection.

The test set will be reserved for final evaluation.

Features containing target information or information
unavailable at prediction time will be excluded from
production model inputs.

The same feature engineering implementation will be
used during training and inference.

## 10. Experiment records

Experiment results will be maintained in:

    experiments/experiment_log.csv

Each recorded experiment will include its identifier,
configuration, random seed, evaluation metric, measured
result, execution time and associated code version.

Technical reports will explain the reasoning behind model
selection and document observed limitations.

Reported performance will be derived from actual program
execution rather than estimated or manually constructed
results.

## 11. Operational and responsible AI considerations

The implementation will examine:

- Model performance across relevant customer and city groups.
- Reliability under distribution changes.
- Inference latency and operational monitoring.
- Data privacy and sensitive information handling.
- Prompt injection and unsupported response generation.
- Model limitations and human oversight requirements.

Repository credentials, private keys and authentication
tokens must not be committed.

The application is intended for academic evaluation rather
than operational deployment.

## 12. Verification

Verification records will be maintained in:

    docs/verification_log.md

Model documentation will be maintained in:

    docs/model_cards/

The final verification process will include dependency
installation, data reproduction, model loading, automated
tests and application execution from a fresh repository clone.

## 13. Implementation status

| Component | Status |
|:----------|:-------|
| Repository setup | Complete |
| Development infrastructure | Complete |
| Directory structure | Complete |
| Python virtual environment | Complete |
| Dataset generation | Completed |
| Data preparation and statistical audit | Pending |
| Predictive modelling | Pending |
| Customer intelligence | Pending |
| Customer support assistant | Pending |
| Serving and MLOps | Pending |
| Final reproduction | Pending |

## 14. Results

Model development and evaluation have not commenced.
Results will be documented following verified execution
of the relevant assessment scripts.

## Verified dataset contract

All source data is synthetic and generated using the supplied,
unchanged Python generator with seed 2026.

### Reproduction

    python data/generate_data.py

Run from the repository root. The generator writes eight raw datasets.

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

### Orders data dictionary

| Column | Meaning |
|---|---|
| order_id | Order identifier |
| customer_id | Customer foreign key |
| restaurant_id | Restaurant foreign key |
| order_ts | Order timestamp; two explicit date formats |
| city | Delivery city with deliberate spelling and case inconsistencies |
| items | Basket size; includes impossible zero values |
| order_value_inr | Basket value in INR; includes currency-formatted text |
| distance_km | Delivery distance; includes missing and negative values |
| prep_time_min | Restaurant preparation time in minutes |
| rider_load | Orders already assigned to the rider |
| weather | Clear, rain, heavy_rain or encoded missing value NA |
| payment_mode | UPI, card, cash on delivery or wallet |
| promo_used | Binary promotional usage indicator |
| delivery_time_min | Delivery duration; ETA regression target |
| cancelled | Binary cancellation classification target |
| refund_issued | Post-outcome indicator; deliberate leakage feature |

### Supporting dataset schemas

| File | Columns and purpose |
|---|---|
| restaurants.csv | restaurant_id, cuisine, rating, avg_prep_min, price_tier; restaurant attributes |
| customers.csv | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share; segmentation |
| anomaly_truth.csv | order_id; injected anomaly ground truth, used only for evaluation |
| interactions.csv | user_id, restaurant_id, rating; independent recommendation panel |
| tickets.csv | ticket_id, text, category; support-ticket classification |
| help_center.json | doc_id, text; synthetic policy corpus |
| golden_set.json | question, expected_doc_id; retrieval evaluation |

The raw orders contain 12,000 distinct orders and 400 exact duplicates.
All eight generated files passed independent checksum reproduction.

Part A produces data/train.csv, data/test.csv,
data/train_imputed.csv and data/test_imputed.csv.
Raw datasets remain unchanged during downstream analysis.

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

Part B uses the immutable Part A training and test partitions.

### Dependency installation

    python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

The requirements file records the resolved CPU-only modelling environment.

### Execution

    PYTHONPATH=. python scripts/partB_eta.py
    PYTHONPATH=. python scripts/partB_cancel.py
    PYTHONPATH=. python scripts/partB_neural.py
    PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py' -v

### Verified outputs

| Metric | Result |
|---|---|
| Selected ETA model | ElasticNet |
| ETA test RMSE | 4.920069 minutes |
| ETA test MAE | 3.536703 minutes |
| ETA test R-squared | 0.888721 |
| ETA experiment records | 80 |
| Selected cancellation model | Weighted XGBoost |
| Cancellation operating threshold | 0.57 |

Reports: reports/partB_eta_model.md,
reports/partB_cancel_risk.md and
reports/partB_neural_challenger.md.

The saved classifiers and regression pipeline use training-derived
feature transformations. Cancellation thresholds are selected using
training out-of-fold or validation probabilities only.

The neural challenger reuses the Stage 2 fitted preprocessing as
prescribed by the assessment. Its validation limitation is documented
in the corresponding report.

## Verified predictive model summary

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
| Automated regression tests | 17 passed |

The two original audit defects were resolved through targeted
verification. All four model checksums were preserved.

The neural challenger is retained for comparative evaluation.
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

## Part C acceptance results

The independent Part C acceptance audit passed 200 automated checks
without failure. All 24 regression tests passed.

The three customer segments account for all 1800 customer records.
The recommendation system reduces held-out RMSE from 1.17510476
to 1.00545019 and reproduces all three reference recommendation lists.

The anomaly detector achieved F1=1.0 on the injected synthetic
benchmark. This result must not be extrapolated to real-world
anomaly detection.

Part A data and Part B model artifacts remain unchanged.

## Pre-Part-D data contract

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

## Pre-Part-D reproduction register

Execute from the repository root in a Python 3.11 or 3.12
virtual environment. The verified environment uses Python 3.12.

    python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
    python -m pip check

The full reproduction sequence for Parts A-C is:

    python data/generate_data.py
    PYTHONPATH=. python scripts/partA_clean_and_audit.py
    PYTHONPATH=. python scripts/partB_eta.py
    PYTHONPATH=. python scripts/partB_cancel.py
    PYTHONPATH=. python scripts/partB_neural.py
    PYTHONPATH=. python scripts/partC_customer_intelligence.py

Run the full sequence in a separate checkout because the scripts
regenerate their corresponding data, reports and model artifacts.

The pre-Part-D review preserves existing trained models and
executes independent checks:

    PYTHONPATH=. python scripts/review_parts_abc.py
    PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py' -v

The review report is recorded in `docs/pre_partD_review.md`.
Part D and Part E reproduction commands will be added after implementation.

The instructor's formal report names and evaluation criteria
take precedence over illustrative filenames and example metrics.

## Part D — Support assistant

The local backend selection is recorded in `app/support_config.json`.

- language: local; Qwen/Qwen2.5-0.5B-Instruct; 7ae557604adf67be50417f59c2c2f167def9a775
- embedding: local; sentence-transformers/all-MiniLM-L6-v2; 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
- reranker: local; cross-encoder/ms-marco-MiniLM-L6-v2; 233902d25c440f23af6f7d6e94d2946bac0bee0a

Selected retrieval strategy: reranked.

Dense refusal threshold: 0.30.

    PYTHONPATH=. python scripts/partD_build_index.py
    PYTHONPATH=. python scripts/partD_support_assistant.py --human-review

The persisted Chroma collection is rebuilt from the committed
policies. No paid API or secret is required.

The evaluation report is `reports/partD_support_assistant.md`.
Human grades must be supplied by the author; the report states
whether this requirement is complete.

The earlier pre-Part-D review is a checkpoint-specific audit
of its original dependency set, not a post-Part-D environment test.

## Part D — answerability decision

The support assistant retains its original guards and uses a frozen development-only relevance decision. See `reports/partD_answerability.md` and `reports/partD_support_assistant.md`. Reproduce the development fit with `PYTHONPATH=. python scripts/partD_answerability.py`.

## Part E — Running the service

Install the pinned dependencies:

    python -m pip install -r requirements.txt
    python -m pip check

Run the service:

    PYTHONPATH=. python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log

Execute the API checks:

    PYTHONPATH=. python tests/api_checks.py

Reproduce release gates, latency, drift and city fairness:

    PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py

The acceptance runner uses the FastAPI in-process ASGI test client.
The six endpoints and actual saved models are exercised without
requiring a separate listening server.

Uvicorn application startup was observed in the Codespace, but the
process received SIGTERM before network readiness verification.
The Dockerfile is present; Docker image execution was not verified.

Configured support-model files must be available in the local
model cache or retrieved during setup.

See the Part E report and model cards for measured results and
deployment boundaries.
