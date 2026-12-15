# Engineering decisions

| ID | Decision | Rationale |
|---|---|---|
| ADR-001 | Browser-based Linux development | Avoid local hardware constraints |
| ADR-002 | Python 3.12 with isolated dependencies | Runtime compatibility and reproducibility |
| ADR-003 | Preserve the original generator and seed 2026 | Deterministic synthetic data |
| ADR-004 | Version all eight generated datasets | Assessment requirement |
| ADR-005 | Fit statistical transformations on training data only | Prevent evaluation leakage |
| ADR-006 | Exclude runtime logs and retrieval storage | Regenerable runtime state |
| ADR-007 | Private development repository, public final submission | Controlled development and grader access |
| ADR-008 | Preserve genuine commit timestamps | Academic and engineering integrity |

The eight-day commit requirement cannot be satisfied within the remaining
submission window and requires instructor clarification.

Further decisions will be recorded after measured experiments.

## Part A decisions

| ID | Decision | Rationale |
|---|---|---|
| ADR-009 | Parse both timestamp formats explicitly | Prevent silent day-month reversal |
| ADR-010 | Stratify the order split on cancellation | Preserve representation of the rare positive class |
| ADR-011 | Preserve extreme valid baskets | Retain anomaly-detection evidence for Part C |
| ADR-012 | Maintain separate raw and imputed partitions | Support fold-local imputation in Part B |
| ADR-013 | Apply training-derived IQR fences to both partitions | Avoid held-out information leakage |
| ADR-014 | Independently verify pandas aggregations using NumPy | Establish numerical equivalence |
| ADR-015 | Exclude identifiers and outcome-derived columns from exploratory feature correlations | Avoid misleading feature associations |

## Part B decisions

| ID | Decision | Rationale |
|---|---|---|
| ADR-016 | Retain estimated preparation time and current rider load | Assumed available at order-time inference |
| ADR-017 | Embed restaurant frequency counts in the feature transformer | Reuse fixed training-derived values |
| ADR-018 | Use reference-category encoding for linear models | Prevent dummy-variable rank deficiency |
| ADR-019 | Isolate XGBoost early stopping from cross-validation | Prevent missing evaluation-set failures |
| ADR-020 | Select classifiers by training CV average precision | Address rare-event imbalance |
| ADR-021 | Apply SMOTE inside the fitting pipeline | Prevent resampling leakage |
| ADR-022 | Optimise threshold using asymmetric operating costs | Minimise expected dispatch and confirmation costs |
| ADR-023 | Verify SHAP against raw margins | Preserve explanation additivity |
| ADR-024 | Reuse Stage 2 preprocessing for the neural challenger | Follow the assessment protocol |
| ADR-025 | Use CPU-only training dependencies | Respect infrastructure and financial constraints |

Model promotion requires independent validation beyond the synthetic
assessment test set.

## Part B model selection and remediation decisions

| ID | Decision | Rationale |
|---|---|---|
| ADR-026 | Retain ElasticNet for ETA serving | Selected by validation RMSE; held-out RMSE 4.920069 minutes |
| ADR-027 | Retain weighted XGBoost for cancellation serving | Higher held-out average precision and lower operating cost than the neural challenger |
| ADR-028 | Apply cancellation threshold 0.57 | Minimum recorded training OOF operating cost |
| ADR-029 | Preserve neural challenger as a comparative artifact | Additional architecture does not justify promotion on the measured results |
| ADR-030 | Preserve verified model binaries during compatibility remediation | Prediction equivalence and unchanged artifact checksums |

The serving choice is provisional for this synthetic assessment.
Real-world promotion requires independent operational validation.
