# Pre-Part-D engineering review

Recorded: 2026-12-16T20:38:54+05:30

Original checkpoint: `f032866aee431621b5889078d432374877662674`

Scope: data foundation, predictive modelling and customer intelligence.

## Review summary

| Disposition | Count |
| --- | --- |
| PASS | 225 |
| FAIL | 0 |
| REVIEW | 5 |

## Applied corrections

- Consolidated the complete data dictionary and validation rules.
- Recorded ordered reproduction commands and isolated replay instructions.
- Added 7 missing repository exclusion rules.
- Recorded specification differences and analytical preservation decisions.

## Verification register

| Status | Verification |
| --- | --- |
| PASS | Supported Python runtime: 3.12.3 |
| PASS | Project virtual environment |
| PASS | Dependency compatibility |
| PASS | Installed dependencies match pinned requirements |
| PASS | Active branch is main |
| PASS | Original Part C checkpoint retained in history |
| PASS | Git object integrity |
| PASS | Checkpoint checksum: data/generate_data.py |
| PASS | Checkpoint checksum: data/train.csv |
| PASS | Checkpoint checksum: models/eta_pipeline.joblib |
| PASS | Checkpoint checksum: models/cancel_pipeline.joblib |
| PASS | Checkpoint checksum: models/cancel_threshold.json |
| PASS | Checkpoint checksum: models/cancel_mlp.pt |
| PASS | Checkpoint checksum: reports/partC_customer_intelligence.md |
| PASS | Required assessment report: reports/partA_data_audit.md |
| PASS | Required assessment report: reports/partB_eta_model.md |
| PASS | Required assessment report: reports/partB_cancel_risk.md |
| PASS | Required assessment report: reports/partB_neural_challenger.md |
| PASS | Required assessment report: reports/partC_customer_intelligence.md |
| PASS | Reproduction entry point: scripts/partA_clean_and_audit.py |
| PASS | Reproduction entry point: scripts/partB_eta.py |
| PASS | Reproduction entry point: scripts/partB_cancel.py |
| PASS | Reproduction entry point: scripts/partB_neural.py |
| PASS | Reproduction entry point: scripts/partC_customer_intelligence.py |
| PASS | Previously verified analytical artifacts remain unchanged |
| PASS | Artifact size: models/eta_pipeline.joblib (3,486 bytes) |
| PASS | Artifact size: models/cancel_pipeline.joblib (55,150 bytes) |
| PASS | Artifact size: models/cancel_threshold.json (230 bytes) |
| PASS | Artifact size: models/cancel_mlp.pt (25,845 bytes) |
| PASS | Python syntax: src/__init__.py |
| PASS | Python syntax: src/cleaning.py |
| PASS | Python syntax: src/customer_intelligence.py |
| PASS | Python syntax: src/features.py |
| PASS | Python syntax: src/modelling.py |
| PASS | Python syntax: src/neural.py |
| PASS | Python syntax: src/recommender.py |
| PASS | Python syntax: scripts/partA_clean_and_audit.py |
| PASS | Python syntax: scripts/partB_cancel.py |
| PASS | Python syntax: scripts/partB_eta.py |
| PASS | Python syntax: scripts/partB_neural.py |
| PASS | Python syntax: scripts/partC_customer_intelligence.py |
| PASS | Python syntax: scripts/partC_review_foundation.py |
| PASS | Python syntax: scripts/partA_verify_environment.py |
| PASS | Python syntax: tests/test_cleaning.py |
| PASS | Python syntax: tests/test_customer_intelligence.py |
| PASS | Python syntax: tests/test_predictive_models.py |
| PASS | Raw order schema matches the formal data dictionary |
| PASS | Raw order count: 12400 |
| PASS | 400 exact duplicates |
| PASS | 12000 distinct source order identifiers |
| PASS | restaurants.csv: 240 records |
| PASS | customers.csv: 1800 records |
| PASS | interactions.csv: 19694 records |
| PASS | tickets.csv: 600 records |
| PASS | anomaly_truth.csv: 120 records |
| PASS | 18 support policies |
| PASS | 16 golden retrieval questions |
| PASS | Support policy identifiers are unique |
| PASS | Every golden question references an existing policy |
| PASS | Six prescribed support-ticket categories |
| PASS | Raw input: rows and missing cells match reference |
| PASS | Duplicate removal: rows and missing cells match reference |
| PASS | String normalisation: rows and missing cells match reference |
| PASS | Type correction: rows and missing cells match reference |
| PASS | Invalid order removal: rows and missing cells match reference |
| PASS | Independent cleaning leaves no exact duplicates |
| PASS | Exactly five canonical cities |
| PASS | All order timestamps fall within the required window |
| PASS | 9568 training orders |
| PASS | 2392 held-out orders |
| PASS | Unique identifiers in both partitions |
| PASS | No order crosses the train-test boundary |
| PASS | All independently cleaned orders accounted for |
| PASS | Independent stratification on cancelled with seed 42 |
| PASS | Training partition preserves 1148 missing cells |
| PASS | Test partition preserves 289 missing cells |
| PASS | train: outlier flags use training fences |
| PASS | train: imputation preserves all orders |
| PASS | train: zero remaining missing values |
| PASS | train: training-only median for distance_km |
| PASS | train: training-only median for prep_time_min |
| PASS | train: training-only median for rider_load |
| PASS | train: training-only weather mode |
| PASS | test: outlier flags use training fences |
| PASS | test: imputation preserves all orders |
| PASS | test: zero remaining missing values |
| PASS | test: training-only median for distance_km |
| PASS | test: training-only median for prep_time_min |
| PASS | test: training-only median for rider_load |
| PASS | test: training-only weather mode |
| PASS | Required cleaning functions present |
| PASS | Explicit cleaning assertions present |
| REVIEW | Exception handling must preserve fail-fast behaviour; no blanket exception suppression has been added. |
| PASS | Exact experiment register schema |
| PASS | 80 recorded ETA experiments |
| PASS | Unique experiment identifiers |
| PASS | All experiment data versions match training data |
| PASS | Exactly one FINAL experiment row |
| PASS | No test metrics stored in model-selection rows |
| PASS | Final experiment contains all test metrics |
| PASS | Experiment parameter JSON is readable |
| PASS | ETA: shared feature function is the first step |
| PASS | ETA: training-only restaurant frequency counts |
| PASS | Cancellation: shared feature function is the first step |
| PASS | Cancellation: training-only restaurant frequency counts |
| PASS | ETA predictions are finite |
| PASS | Original ETA baseline |
| PASS | Original ETA RMSE |
| PASS | Original ETA MAE |
| PASS | Original ETA R-squared |
| PASS | Saved ETA pipeline agrees with final experiment |
| PASS | ETA improvement exceeds 30 percent target |
| PASS | Cancellation probabilities are valid |
| PASS | Saved cancellation threshold |
| PASS | Original cancellation PR-AUC |
| PASS | Original cancellation ROC-AUC |
| PASS | Original precision |
| PASS | Original recall |
| PASS | Original F1 |
| PASS | Original business cost |
| PASS | Optimised threshold reduces held-out business cost |
| PASS | Cancellation PR-AUC exceeds twice positive rate |
| REVIEW | Saved-model verification does not refit Part B or re-establish every original cross-validation experiment. The full training replay remains a final reproduction task. |
| PASS | K=2: valid supplementary silhouette score |
| PASS | K=3: valid supplementary silhouette score |
| PASS | K=4: valid supplementary silhouette score |
| PASS | K=5: valid supplementary silhouette score |
| PASS | K=6: valid supplementary silhouette score |
| PASS | K=7: valid supplementary silhouette score |
| PASS | Original K=3 selection preserved |
| PASS | WCSS elbow and exact Dunn index still agree |
| PASS | All three segment populations match the checkpoint |
| PASS | PCA variance ratios sum to one |
| PASS | Three components retain 95 percent variance |
| PASS | All 120 injected anomalies retained |
| PASS | Original Z-score detector confusion counts reproduced |
| PASS | Original Part A basket-value skewness |
| PASS | Injected extremes inflate the standard deviation |
| PASS | Original recommendation partition reproduced |
| PASS | Rating holdout remains isolated |
| PASS | Global-mean recommendation baseline |
| PASS | Item-based recommendation RMSE |
| PASS | Recommendation model improves on its baseline |
| PASS | User 1: reference top-five list |
| PASS | User 1: previously rated items excluded |
| PASS | User 2: reference top-five list |
| PASS | User 2: previously rated items excluded |
| PASS | User 3: reference top-five list |
| PASS | User 3: previously rated items excluded |
| PASS | Isolated repository checkout created |
| PASS | Original generator: isolated replay exits successfully |
| PASS | Part A cleaning and statistical audit: isolated replay exits successfully |
| PASS | Part C customer intelligence: isolated replay exits successfully |
| PASS | Fresh-checkout data reproduction: generate_data.py |
| PASS | Fresh-checkout data reproduction: orders.csv |
| PASS | Fresh-checkout data reproduction: restaurants.csv |
| PASS | Fresh-checkout data reproduction: customers.csv |
| PASS | Fresh-checkout data reproduction: interactions.csv |
| PASS | Fresh-checkout data reproduction: tickets.csv |
| PASS | Fresh-checkout data reproduction: anomaly_truth.csv |
| PASS | Fresh-checkout data reproduction: help_center.json |
| PASS | Fresh-checkout data reproduction: golden_set.json |
| PASS | Fresh-checkout data reproduction: train.csv |
| PASS | Fresh-checkout data reproduction: test.csv |
| PASS | Fresh-checkout data reproduction: train_imputed.csv |
| PASS | Fresh-checkout data reproduction: test_imputed.csv |
| PASS | Reproduced assessment report: reports/partA_data_audit.md |
| PASS | Byte-identical report reproduction: reports/partA_data_audit.md |
| PASS | Reproduced assessment report: reports/partC_customer_intelligence.md |
| PASS | Byte-identical report reproduction: reports/partC_customer_intelligence.md |
| PASS | At least 12 five-word commits: 23 |
| REVIEW | Eight-day commit requirement remains unmet: 1 author dates and 1 committer dates in IST. |
| REVIEW | Submission visibility requires instructor confirmation: the formal presentation requires a public main-branch link, while the doubt-session notes request private evaluation. |
| PASS | No prohibited files found in reachable Git history |
| PASS | No recognised credential signatures found in historical text |
| REVIEW | Credential scanning is heuristic. It does not establish the absence of arbitrary passwords or secrets in binary artifacts. |
| PASS | Complete existing regression suite passes |
| PASS | All 24 existing Part A-C tests executed |
| PASS | No regression test failures or errors |
| PASS | Runtime or non-submission exclusion: .venv/bin/python |
| PASS | Runtime or non-submission exclusion: src/__pycache__/features.pyc |
| PASS | Runtime or non-submission exclusion: .env |
| PASS | Runtime or non-submission exclusion: logs/predictions.jsonl |
| PASS | Runtime or non-submission exclusion: chroma_store/index.sqlite3 |
| PASS | Runtime or non-submission exclusion: scratch.ipynb |
| PASS | Runtime or non-submission exclusion: notes.pdf |
| PASS | Required submission artifact remains trackable: data/orders.csv |
| PASS | Required submission artifact remains trackable: models/eta_pipeline.joblib |
| PASS | Required submission artifact remains trackable: models/cancel_mlp.pt |
| PASS | Required submission artifact remains trackable: experiments/experiment_log.csv |
| PASS | Required submission artifact remains trackable: reports/partC_customer_intelligence.md |
| PASS | Checkpoint checksum: data/generate_data.py |
| PASS | Checkpoint checksum: data/train.csv |
| PASS | Checkpoint checksum: models/eta_pipeline.joblib |
| PASS | Checkpoint checksum: models/cancel_pipeline.joblib |
| PASS | Checkpoint checksum: models/cancel_threshold.json |
| PASS | Checkpoint checksum: models/cancel_mlp.pt |
| PASS | Checkpoint checksum: reports/partC_customer_intelligence.md |
| PASS | Required assessment report: reports/partA_data_audit.md |
| PASS | Required assessment report: reports/partB_eta_model.md |
| PASS | Required assessment report: reports/partB_cancel_risk.md |
| PASS | Required assessment report: reports/partB_neural_challenger.md |
| PASS | Required assessment report: reports/partC_customer_intelligence.md |
| PASS | Reproduction entry point: scripts/partA_clean_and_audit.py |
| PASS | Reproduction entry point: scripts/partB_eta.py |
| PASS | Reproduction entry point: scripts/partB_cancel.py |
| PASS | Reproduction entry point: scripts/partB_neural.py |
| PASS | Reproduction entry point: scripts/partC_customer_intelligence.py |
| PASS | Previously verified analytical artifacts remain unchanged |
| PASS | Artifact size: models/eta_pipeline.joblib (3,486 bytes) |
| PASS | Artifact size: models/cancel_pipeline.joblib (55,150 bytes) |
| PASS | Artifact size: models/cancel_threshold.json (230 bytes) |
| PASS | Artifact size: models/cancel_mlp.pt (25,845 bytes) |
| PASS | Python syntax: src/__init__.py |
| PASS | Python syntax: src/cleaning.py |
| PASS | Python syntax: src/customer_intelligence.py |
| PASS | Python syntax: src/features.py |
| PASS | Python syntax: src/modelling.py |
| PASS | Python syntax: src/neural.py |
| PASS | Python syntax: src/recommender.py |
| PASS | Python syntax: scripts/partA_clean_and_audit.py |
| PASS | Python syntax: scripts/partB_cancel.py |
| PASS | Python syntax: scripts/partB_eta.py |
| PASS | Python syntax: scripts/partB_neural.py |
| PASS | Python syntax: scripts/partC_customer_intelligence.py |
| PASS | Python syntax: scripts/partC_review_foundation.py |
| PASS | Python syntax: scripts/partA_verify_environment.py |
| PASS | Python syntax: tests/test_cleaning.py |
| PASS | Python syntax: tests/test_customer_intelligence.py |
| PASS | Python syntax: tests/test_predictive_models.py |

## Analytical and engineering evidence

### Source data inventory

| File | Records | Fields |
| --- | --- | --- |
| orders.csv | 12400 | 16 |
| restaurants.csv | 240 | 5 |
| customers.csv | 1800 | 6 |
| interactions.csv | 19694 | 3 |
| tickets.csv | 600 | 3 |
| anomaly_truth.csv | 120 | 1 |
| help_center.json | 18 | 2 |
| golden_set.json | 16 | 2 |

### Independent cleaning sequence

| Cleaning operation | Rows | Missing cells |
| --- | --- | --- |
| Raw input | 12400 | 1245 |
| Duplicate removal | 12000 | 1200 |
| String normalisation | 12000 | 1440 |
| Type correction | 12000 | 1440 |
| Invalid order removal | 11960 | 1437 |

### Saved-model performance

| Metric | Recomputed result |
| --- | --- |
| ETA baseline RMSE | 14.74962409 |
| ETA final RMSE | 4.920068737 |
| ETA MAE | 3.536703126 |
| ETA R-squared | 0.8887207613 |
| ETA RMSE reduction (%) | 66.64275165 |
| Cancellation positive rate | 0.06563545151 |
| Cancellation PR-AUC | 0.3400593498 |
| Cancellation ROC-AUC | 0.7983755824 |
| Cancellation threshold | 0.57 |
| Cancellation precision | 0.2168141593 |
| Cancellation recall | 0.6242038217 |
| Cancellation F1 | 0.3218390805 |
| Optimised cost per 1000 orders | 5179.765886 |
| Default cost per 1000 orders | 5618.729097 |

### Supplementary clustering validation

| K | WCSS | Silhouette score |
| --- | --- | --- |
| 2 | 3587.042519 | 0.5318684971 |
| 3 | 900.6426466 | 0.7056518972 |
| 4 | 811.7905021 | 0.4636823661 |
| 5 | 741.7513261 | 0.2997896943 |
| 6 | 702.1486644 | 0.2891520214 |
| 7 | 667.2130757 | 0.2831610432 |

Highest silhouette score occurs at K=3. The assessed selection remains K=3 because the formal criterion uses the WCSS elbow and exact Dunn index. Silhouette is supplementary evidence, not a new tuning rule.

| Component | Explained variance ratio |
| --- | --- |
| 1 | 0.5341052932 |
| 2 | 0.4045734959 |
| 3 | 0.03369914323 |
| 4 | 0.02762206765 |

PCA is a linear, variance-oriented projection; it can omit low-variance business distinctions. The two-dimensional centroid view retains less than 95 percent of total variance and does not establish complete separation of individual customers.

### Anomaly masking diagnostic

| Population | Mean basket value | Population SD |
| --- | --- | --- |
| All cleaned orders | 1019.227759 | 2721.371324 |
| Excluding known injected anomalies | 758.6405405 | 432.4785567 |

| Diagnostic | Measured value |
| --- | --- |
| Part A training skewness | 10.57780076 |
| Combined population skewness | 10.4566297 |
| Full / background standard deviation | 6.292500013 |
| Operational Z-score true positives | 120 |
| Operational Z-score false positives | 0 |
| Operational Z-score false negatives | 0 |
| Background-reference true positives | 120 |
| Background-reference false positives | 34 |

Strong positive skew and standard-deviation inflation demonstrate susceptibility to masking. However, the evaluated Z-score detector missed none of the injected anomalies. The background-only calculation uses ground-truth labels retrospectively and is a diagnostic, not a deployable detector. It does not replace the original unsupervised evaluation. The synthetic benchmark does not establish perfect performance on future or real-world orders.

### Recommendation regression review

| Metric | Measured value |
| --- | --- |
| Full rating matrix sparsity | 0.9179416667 |
| Global-mean RMSE | 1.175104762 |
| Item-based RMSE | 1.005450194 |
| RMSE reduction (%) | 14.43739938 |

| User | Rank | Restaurant | Predicted rating |
| --- | --- | --- | --- |
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4 |
| 3 | 2 | 11 | 4 |
| 3 | 3 | 12 | 4 |
| 3 | 4 | 13 | 4 |
| 3 | 5 | 14 | 4 |

### Isolated data reproduction

| Data artifact | SHA-256 | Identical |
| --- | --- | --- |
| generate_data.py | 84057653e0b4e86bdf153e13d3be7a55580d44242e2814df267301adfdf9052f | True |
| orders.csv | c56bdc1bb5c7bfb83766184598c08e41b4799b5497c4ffdce55bbe743e9ccd65 | True |
| restaurants.csv | f72e23b27c5521a982e62f865a46e6a28c41c2af04d6e39a4904aa2c5b8c2631 | True |
| customers.csv | 5f9a38f4e2584e21538d8d0b9315e526955c69d899156caf60942144378b50c5 | True |
| interactions.csv | 277a9c3b28dece7640d45f5e8243b4ad4b805709c49d9bf84e0f6a689e222fd5 | True |
| tickets.csv | ca8371669cdc407f30f6e829bd7e7332a3fbb8c3c09b239774764069d91449bc | True |
| anomaly_truth.csv | f6220ade8d790b1d7df650a6a2c304a16a567a570eb108e47c6e7ff515b2de9f | True |
| help_center.json | ec9aad976efa413857577827094680c7c7fd8cddc12810639f8ebf921d9c1720 | True |
| golden_set.json | 412a76dc2c5d4e5bc0f5f53cd1f7c7cacc9325bc823dd6c351a819da7fced189 | True |
| train.csv | 243f86b5baad4ccab41afab96bfb682413cedcd3d7280077672829f4a610c0c6 | True |
| test.csv | 25dd0a7743c880e05c17514d5c68d913a5e9e05014f041025f43464ac807ca2f | True |
| train_imputed.csv | 5abc7d1959b796461cf86ad38add0df1e997f5415805b62d491baadb198108f3 | True |
| test_imputed.csv | de453cd928259c5c12af38c6e73da02d1122a60fe14f2db60f9c447420dbf325 | True |

The replay used a separate checkout with the existing pinned Python environment. It did not overwrite the primary repository's data, models or reports.

### Git chronology

| Commit | Author date (IST) | Committer date (IST) | Words |
| --- | --- | --- | --- |
| f032866 | 2026-12-15 | 2026-12-15 | 7 |
| 3cd990c | 2026-12-15 | 2026-12-15 | 7 |
| 5d171a3 | 2026-12-15 | 2026-12-15 | 6 |
| ac26c58 | 2026-12-15 | 2026-12-15 | 7 |
| 36e212e | 2026-12-15 | 2026-12-15 | 6 |
| 07a1b31 | 2026-12-15 | 2026-12-15 | 7 |
| 04c8f0b | 2026-12-15 | 2026-12-15 | 6 |
| ada9569 | 2026-12-15 | 2026-12-15 | 6 |
| 48ce979 | 2026-12-15 | 2026-12-15 | 7 |
| 8c9dd66 | 2026-12-15 | 2026-12-15 | 7 |
| 4ec72bd | 2026-12-15 | 2026-12-15 | 5 |
| c4d0b85 | 2026-12-15 | 2026-12-15 | 7 |
| c38a3e9 | 2026-12-15 | 2026-12-15 | 6 |
| 959bc36 | 2026-12-15 | 2026-12-15 | 6 |
| dddee15 | 2026-12-15 | 2026-12-15 | 7 |
| 381dd08 | 2026-12-15 | 2026-12-15 | 6 |
| 34a8124 | 2026-12-15 | 2026-12-15 | 6 |
| 388ecf5 | 2026-12-15 | 2026-12-15 | 6 |
| 8b71a75 | 2026-12-15 | 2026-12-15 | 6 |
| 9f10311 | 2026-12-15 | 2026-12-15 | 6 |
| 01d4441 | 2026-12-15 | 2026-12-15 | 6 |
| bebc895 | 2026-12-15 | 2026-12-15 | 6 |
| 3d66e8c | 2026-12-15 | 2026-12-15 | 5 |

Qualifying commits: 23.

Distinct author dates: 1.

Distinct committer dates: 1.

Existing timestamps have not been altered. Any remaining date-based assessment shortfall must be reported honestly rather than repaired through backdating.

### Repository security review

| Check | Result |
| --- | --- |
| Historical commits inspected | 24 |
| Historical paths inspected | 56 |
| Unique text blobs scanned | 60 |
| Binary blobs excluded from text scan | 3 |
| Prohibited historical paths | 0 |
| Recognised credential signatures | 0 |

Matched credential values are never printed. Any finding requires manual investigation and, where relevant, credential revocation before publication.

### Automated regression evidence

    test_cleaning_sequence_and_input_immutability (test_cleaning.CleaningTests.test_cleaning_sequence_and_input_immutability) ... ok
    test_explicit_date_formats (test_cleaning.CleaningTests.test_explicit_date_formats) ... ok
    test_imputation_does_not_learn_from_test_data (test_cleaning.CleaningTests.test_imputation_does_not_learn_from_test_data) ... ok
    test_invalid_date_format_rejected (test_cleaning.CleaningTests.test_invalid_date_format_rejected) ... ok
    test_outlier_fences_use_training_data_only (test_cleaning.CleaningTests.test_outlier_fences_use_training_data_only) ... ok
    test_anomaly_confusion_metrics (test_customer_intelligence.CustomerIntelligenceTests.test_anomaly_confusion_metrics) ... ok
    test_cluster_selection_agreement (test_customer_intelligence.CustomerIntelligenceTests.test_cluster_selection_agreement) ... ok
    test_dunn_index_matches_definition (test_customer_intelligence.CustomerIntelligenceTests.test_dunn_index_matches_definition) ... ok
    test_neighbour_limit_and_similarity_ties (test_customer_intelligence.CustomerIntelligenceTests.test_neighbour_limit_and_similarity_ties) ... ok
    test_positive_similarity_and_weighted_prediction (test_customer_intelligence.CustomerIntelligenceTests.test_positive_similarity_and_weighted_prediction) ... ok
    test_recommendation_excludes_known_items_and_orders_ties (test_customer_intelligence.CustomerIntelligenceTests.test_recommendation_excludes_known_items_and_orders_ties) ... ok
    test_user_mean_and_cold_start_fallback (test_customer_intelligence.CustomerIntelligenceTests.test_user_mean_and_cold_start_fallback) ... ok
    test_business_cost (test_predictive_models.PredictiveModelTests.test_business_cost) ... ok
    test_experiment_register (test_predictive_models.PredictiveModelTests.test_experiment_register) ... ok
    test_feature_leakage_exclusion (test_predictive_models.PredictiveModelTests.test_feature_leakage_exclusion) ... ok
    test_model_sizes (test_predictive_models.PredictiveModelTests.test_model_sizes) ... ok
    test_neural_parameter_count (test_predictive_models.PredictiveModelTests.test_neural_parameter_count) ... ok
    test_outcome_changes_do_not_change_features (test_predictive_models.PredictiveModelTests.test_outcome_changes_do_not_change_features) ... ok
    test_saved_cancellation_pipeline (test_predictive_models.PredictiveModelTests.test_saved_cancellation_pipeline) ... ok
    test_saved_eta_pipeline (test_predictive_models.PredictiveModelTests.test_saved_eta_pipeline) ... ok
    test_saved_neural_checkpoint (test_predictive_models.PredictiveModelTests.test_saved_neural_checkpoint) ... ok
    test_smote_pipeline_order (test_predictive_models.PredictiveModelTests.test_smote_pipeline_order) ... ok
    test_threshold_search (test_predictive_models.PredictiveModelTests.test_threshold_search) ... ok
    test_unknown_restaurant_frequency (test_predictive_models.PredictiveModelTests.test_unknown_restaurant_frequency) ... ok

    ----------------------------------------------------------------------
    Ran 24 tests in 2.248s

    OK

## Outstanding assessment work

Parts D and E, final dependency restoration in a fresh environment, full predictive-model training reproduction, academic interpretation review and submission compliance remain outstanding. Repository visibility must be confirmed before publication. Commit-date shortfalls are not concealed.

Historical acceptance record. Checksum entries refer to the files and checkpoint inspected when this review was originally performed.
