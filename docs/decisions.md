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

## Part C engineering decisions

| ID | Decision | Rationale |
|---|---|---|
| ADR-031 | Select customer clusters using WCSS and the exact Dunn index | Balance compactness and separation without relying on the generator's hidden segment labels |
| ADR-032 | Use PCA for descriptive dimensionality reduction | Quantify retained variance without replacing the clustering feature space |
| ADR-033 | Combine cleaned partitions only for unsupervised anomaly analysis | Follow the Part C specification without changing supervised model inputs |
| ADR-034 | Evaluate anomaly detection against eligible injected order IDs | Avoid counting orders outside the cleaned evaluation population |
| ADR-035 | Compare anomaly detectors by F1, then precision and recall | Balance detection coverage with unnecessary investigations |
| ADR-036 | Separate recommender evaluation from full-data recommendation fitting | Prevent held-out rating leakage and exclude all previously rated restaurants |
| ADR-037 | Use positive cosine neighbours with deterministic tie-breaking | Reproduce the specified recommendation formula |

The anomaly deployment choice is retrospective and requires
prospective validation before operational use.

## Part C analytical selection decisions

| ID | Decision | Rationale |
|---|---|---|
| ADR-038 | Retain three customer segments | Both the WCSS elbow and maximum Dunn index select K=3 |
| ADR-039 | Retain three PCA components when 95 percent variance is required | Three components preserve 97.237793 percent |
| ADR-040 | Prefer the Z-score detector for a controlled anomaly-review pilot | All 120 eligible injected anomalies were detected without false positives |
| ADR-041 | Retain item-based collaborative filtering as the recommendation baseline | Held-out RMSE is 14.437399 percent below the global-mean predictor |

Detector selection is retrospective. A separate prospective
evaluation is required before production deployment.

Recommendation scores are comparative model outputs, not guarantees
of customer satisfaction. Segment actions require independent
business-impact measurement.

## Part C analytical consolidation decisions

| ID | Decision | Reason |
|---|---|---|
| ADR-042 | Retain cancellation-stratified data partitions | The formal assessment explicitly specifies the cancelled target and seed 42 |
| ADR-043 | Preserve verified predictive model selections | Instructor metrics are illustrative, not alternative selection criteria |
| ADR-044 | Use silhouette as supplementary clustering evidence | The formal selection remains based on WCSS and exact Dunn index |
| ADR-045 | Separate anomaly masking diagnostics from detector fitting | Ground-truth anomaly labels must not determine the unsupervised detector |
| ADR-046 | Preserve the original formal report filenames | Exact assessment paths take precedence over session examples |
| ADR-047 | Confirm submission visibility before publication | Formal instructions and doubt-session notes differ |
| ADR-048 | Preserve actual Git timestamps | Commit chronology must reflect genuine development activity |
| ADR-049 | Replay data and customer intelligence in an isolated checkout | Avoid overwriting independently verified primary artifacts |

The retrospective anomaly diagnostic is not a production detector.
The supplementary review does not select new predictive models,
change thresholds or refit Part B using the held-out test set.

## Part D engineering decisions

| ID | Decision | Reason |
|---|---|---|
| ADR-050 | Select each local model or permitted fallback independently | Resource constraints must be recorded rather than concealed |
| ADR-051 | Preserve policy identifiers in indexed strings | Exact policy references are searchable |
| ADR-052 | Use cosine Chroma retrieval and RRF with k=60 | Comparable dense, sparse and hybrid retrieval |
| ADR-053 | Select refusal threshold on the specified benchmark | Balance in-scope acceptance against unsupported questions |
| ADR-054 | Require supported policy excerpts and sanitise output | Reduce unsupported claims and personal-data disclosure |
| ADR-055 | Collect author-entered accuracy grades separately | Human assessment must not be fabricated |

The threshold, retriever and model selection are retrospective.
The small synthetic benchmark is not evidence of production safety.

## Part D learned relevance decision

Retain the original dense similarity threshold and injection checks. The learned decision uses six retrieval features and a regularised logistic model fitted on 30 development queries. The 24-question retrospective benchmark is not a held-out estimate of generalisation.


## Part E release decisions

| Context | Decision | Consequence |
| --- | --- | --- |
| Training-serving consistency | Reuse saved feature-building pipelines | Frozen restaurant frequencies and preprocessing remain unchanged |
| Rare cancellation outcomes | Validate average precision against prevalence | Accuracy alone cannot establish an acceptable release |
| Operational data shifts | Monitor raw inputs using KS and reference-bin PSI | Detect changes before considering retraining |
| Customer privacy | Omit identifiers and free-text requests from prediction logs | Reduced disclosure risk, but reduced case-level traceability |
| Human intervention | Use confirmation and call bands derived from the training cost sweep | Human decisions remain separate from automated predictions |

## Operational risk register

| Risk | Control | Remaining limitation |
| --- | --- | --- |
| Incorrect ETA | Positive-output gate and city residual monitoring | Synthetic validation does not establish delivery guarantees |
| Missed cancellation | Cost-based threshold and human oversight | Real intervention outcomes are unmeasured |
| Unsupported support answer | Retrieval threshold and input/output guards | Two retrospective false refusals remain |
| Customer data exposure | Minimal numerical logging | External deployment requires additional privacy and authentication controls |
| Distribution shift | Six numeric inputs and categorical weather monitoring | Retraining requires independent validation |
