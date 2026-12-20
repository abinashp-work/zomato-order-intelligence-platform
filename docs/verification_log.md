# Engineering Verification Log

Project: Zomato Order Intelligence Platform
Author: Abinash Panda
Reference: CAPSTONE-01

## Infrastructure

| Parameter | Configuration |
|---|---|
| Provider | GitHub Codespaces |
| Operating system | Ubuntu 24.04.5 LTS |
| Kernel | 6.8.0-1070-azure |
| Architecture | x86_64 |
| CPU | 2 cores |
| Memory | 7.8 GiB |
| Filesystem capacity | 32 GiB |
| Python | 3.12.3 |
| Git | 2.56.0 |
| GitHub CLI | 2.103.3 |
| Docker CLI | 29.9.2-2 |
| Branch | main |

Infrastructure specifications were recorded on 15 December 2026.
Docker runtime verification remains pending.

## Foundation verification

| Reference | Activity | Result |
|---|---|---|
| GH-01 | Account security and billing | Self-verified |
| GH-02 | Repository creation | Verified |
| GH-03 | Remote development environment | Operational |
| GH-04 | Infrastructure and Git authentication | Passed |
| GH-05 | Repository structure | Passed |
| GH-06 | Documentation and Git exclusions | Passed |
| GH-07 | Python environment and dependencies | Passed |

## Incident register

| Reference | Issue | Resolution | Status |
|---|---|---|---|
| INC-001 | DNS resolution failure | Browser Secure DNS configuration | Resolved |
| INC-002 | Markdown trailing whitespace | Metadata formatting correction | Resolved |
| INC-003 | Missing ensurepip dependency | Installed python3.12-venv | Resolved |
| INC-004 | Incomplete shell input | Corrected command formatting | Recovery initiated |

## Environment verification

Executed: 2026-12-15 20:19:09 IST

Command: `.venv/bin/python scripts/partA_verify_environment.py`

    No broken requirements found.
    Python: 3.12.3
    Platform: Linux x86_64
    numpy==2.5.5
    pandas==3.1.2
    scipy==1.18.1
    scikit-learn==1.10.0
    joblib==1.6.0
    Directories verified: 14
    Numerical verification passed
    Environment verification passed

## Assessment status

| Component | Status |
|---|---|
| Dataset generation | Pending |
| Part A: Data foundation | Pending |
| Part B: Predictive modelling | Pending |
| Part C: Customer intelligence | Pending |
| Part D: Support assistant | Pending |
| Part E: Serving and responsible AI | Pending |
| Fresh-clone reproduction | Pending |

## Constraints

Development commenced on 15 December 2026. The assessment
requires commits across at least eight distinct calendar days.
The existing development window does not satisfy this condition.

Commit timestamps will remain authentic. Instructor clarification
is required regarding the commit frequency requirement and final
repository visibility.

No model performance results have been recorded.

## GH-10: Dataset integrity and reproduction

Executed: 2026-12-15T20:57:31.384414+05:30

The original generator passed source integrity verification.
Independent execution reproduced all eight raw dataset checksums.

Actual generator output:

    orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
    cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
    interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16

| Artifact | SHA-256 |
|---|---|
| data/generate_data.py | `84057653e0b4e86bdf153e13d3be7a55580d44242e2814df267301adfdf9052f` |
| data/restaurants.csv | `f72e23b27c5521a982e62f865a46e6a28c41c2af04d6e39a4904aa2c5b8c2631` |
| data/customers.csv | `5f9a38f4e2584e21538d8d0b9315e526955c69d899156caf60942144378b50c5` |
| data/orders.csv | `c56bdc1bb5c7bfb83766184598c08e41b4799b5497c4ffdce55bbe743e9ccd65` |
| data/anomaly_truth.csv | `f6220ade8d790b1d7df650a6a2c304a16a567a570eb108e47c6e7ff515b2de9f` |
| data/interactions.csv | `277a9c3b28dece7640d45f5e8243b4ad4b805709c49d9bf84e0f6a689e222fd5` |
| data/tickets.csv | `ca8371669cdc407f30f6e829bd7e7332a3fbb8c3c09b239774764069d91449bc` |
| data/help_center.json | `ec9aad976efa413857577827094680c7c7fd8cddc12810639f8ebf921d9c1720` |
| data/golden_set.json | `412a76dc2c5d4e5bc0f5f53cd1f7c7cacc9325bc823dd6c351a819da7fced189` |

INC-005 through INC-009 were resolved through source restoration,
filename correction, runtime exclusions and experiment schema reconciliation.

Part A cleaning and statistical acceptance checks remain pending.

## GH-11: Part A verification

Executed: 2026-12-15T21:04:09.119686+05:30

Commands:

    PYTHONPATH=. python -m unittest discover -s tests -p test_cleaning.py -v
    PYTHONPATH=. python scripts/partA_clean_and_audit.py

Actual execution output:

    test_cleaning_sequence_and_input_immutability (test_cleaning.CleaningTests.test_cleaning_sequence_and_input_immutability) ... ok
    test_explicit_date_formats (test_cleaning.CleaningTests.test_explicit_date_formats) ... ok
    test_imputation_does_not_learn_from_test_data (test_cleaning.CleaningTests.test_imputation_does_not_learn_from_test_data) ... ok
    test_invalid_date_format_rejected (test_cleaning.CleaningTests.test_invalid_date_format_rejected) ... ok
    test_outlier_fences_use_training_data_only (test_cleaning.CleaningTests.test_outlier_fences_use_training_data_only) ... ok

    ----------------------------------------------------------------------
    Ran 5 tests in 0.089s

    OK
    Part A: cleaning and statistical audit
    Raw orders: rows=12400, missing_cells=1245
    1. Exact duplicate removal: rows=12000, missing_cells=1200
    2. String standardisation: rows=12000, missing_cells=1440
    3. Type correction: rows=12000, missing_cells=1440
    4. Impossible value removal: rows=11960, missing_cells=1437
    Training partition: rows=9568, missing_cells=1148
    Test partition: rows=2392, missing_cells=289
    Training after outlier flag: rows=9568, missing_cells=1148
    Test after outlier flag: rows=2392, missing_cells=289
    Training after imputation: rows=9568, missing_cells=0
    Test after imputation: rows=2392, missing_cells=0
    Cleaned orders: 11960
    Training orders: 9568
    Test orders: 2392
    Outlier fences: -589.000000, 2059.000000
    Training outliers: 124
    Test outliers: 30
    Training-derived imputation: {'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0, 'weather': 'clear'}
    Restaurant merge unmatched rows: 0
    Customer merge unmatched rows: 0
    NumPy late-delivery maximum difference: 0
    NumPy city-weather maximum difference: 1.06581410364e-13
    Skewness delivery_time_min: original=0.71726037, log1p=-0.073006474
    Skewness order_value_inr: original=10.577801, log1p=0.67405172
    Correlation distance_km: 0.78200538
    Correlation prep_time_min: 0.37028242
    Correlation rider_load: 0.1914503
    Shapiro-Wilk clear: W=0.96582349, p=2.1746674e-09
    Shapiro-Wilk rain: W=0.98234381, p=9.2317376e-06
    Mann-Whitney U: statistic=5216525, p=3.269917e-65
    Kruskal-Wallis: statistic=2.9935916, p=0.55889841
    Chi-square independence: statistic=182.22491, p=2.9172325e-39
    Mean ETA 95% CI: [53.624911, 54.208304]
    Raw source integrity: passed
    Report: reports/partA_data_audit.md
    Part A acceptance assertions passed

The cleaning tests and Part A execution assertions passed.
Raw source integrity was verified before and after execution.
The four partition files were checked after CSV serialisation.

## GH-12–14: Part B execution verification

Executed: 2026-12-15T21:16:02.626246+05:30

Actual execution and test output:

    Linear design rank: 33/33
    KNN: 15 configurations evaluated
    Ridge: 8 configurations evaluated
    Lasso: 8 configurations evaluated
    ElasticNet: 24 configurations evaluated
    XGBoost: 20 configurations evaluated
    XGBoost best iteration: 119
    ETA model: ElasticNet
    ETA baseline RMSE: 14.749624
    ETA final RMSE: 4.920069
    ETA final MAE: 3.536703
    ETA final R2: 0.888721
    RMSE reduction: 66.64%
    Experiment runs: 80
    ETA artifact size: 3,486 bytes
    Stage B1 execution passed
    Logistic regression: CV AP=0.262162, SD=0.037993
    Weighted logistic regression: CV AP=0.249871, SD=0.033205
    SMOTE logistic regression: CV AP=0.249714, SD=0.030155
    Weighted random forest: CV AP=0.253412, SD=0.033971
    Weighted XGBoost: CV AP=0.267517, SD=0.029369
    Manual precision, recall and F1 assertions passed
    Root Gini verified: 0.1222916096
    SHAP additivity Highest risk: error=1.90734863e-06
    SHAP additivity Median risk: error=2.38418579e-07
    SHAP additivity Lowest risk: error=9.53674316e-07
    Cancellation model: Weighted XGBoost
    Cancellation CV PR-AUC: 0.267517
    Cancellation test PR-AUC: 0.340059
    Leaky logistic test ROC-AUC: 0.997977
    Selected threshold: 0.57
    Test precision: 0.216814
    Test recall: 0.624204
    Test cost per 1000: INR 5179.77
    Default cost per 1000: INR 5618.73
    Cancellation artifact size: 55,150 bytes
    Stage B2 execution passed
    /workspaces/zomato-order-intelligence-platform/scripts/partB_neural.py:75: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
      labels = torch.as_tensor(y, dtype=torch.float32)
    MLP input features: 38
    Parameter formula: 4801
    Parameter enumeration: 4801
    Epoch 01: loss=1.306938, val_ap=0.225866, lr=0.001
    Epoch 02: loss=1.148600, val_ap=0.264930, lr=0.001
    Epoch 03: loss=1.087645, val_ap=0.284440, lr=0.001
    Epoch 04: loss=1.056116, val_ap=0.291969, lr=0.001
    Epoch 05: loss=1.023930, val_ap=0.292067, lr=0.001
    Epoch 06: loss=0.997998, val_ap=0.301283, lr=0.001
    Epoch 07: loss=0.976273, val_ap=0.300303, lr=0.001
    Epoch 08: loss=0.956307, val_ap=0.297762, lr=0.001
    Epoch 09: loss=0.940444, val_ap=0.298764, lr=0.001
    Epoch 10: loss=0.923854, val_ap=0.298106, lr=0.001
    Epoch 11: loss=0.912162, val_ap=0.296249, lr=0.0005
    Epoch 12: loss=0.895894, val_ap=0.291519, lr=0.0005
    Epoch 13: loss=0.885366, val_ap=0.298884, lr=0.0005
    Epoch 14: loss=0.877406, val_ap=0.294165, lr=0.0005
    Best MLP epoch: 6
    Best MLP validation PR-AUC: 0.301283
    MLP threshold: 0.73
    MLP test PR-AUC: 0.267695
    MLP test precision: 0.254167
    MLP test recall: 0.388535
    MLP cost per 1000: INR 5938.55
    Classical cost per 1000: INR 5179.77
    Checkpoint reload equivalence passed
    Stage B3 execution passed
    test_cleaning_sequence_and_input_immutability (test_cleaning.CleaningTests.test_cleaning_sequence_and_input_immutability) ... ok
    test_explicit_date_formats (test_cleaning.CleaningTests.test_explicit_date_formats) ... ok
    test_imputation_does_not_learn_from_test_data (test_cleaning.CleaningTests.test_imputation_does_not_learn_from_test_data) ... ok
    test_invalid_date_format_rejected (test_cleaning.CleaningTests.test_invalid_date_format_rejected) ... ok
    test_outlier_fences_use_training_data_only (test_cleaning.CleaningTests.test_outlier_fences_use_training_data_only) ... ok
    test_business_cost (test_predictive_models.PredictiveModelTests.test_business_cost) ... ok
    test_experiment_register (test_predictive_models.PredictiveModelTests.test_experiment_register) ... ok
    test_feature_leakage_exclusion (test_predictive_models.PredictiveModelTests.test_feature_leakage_exclusion) ... /workspaces/zomato-order-intelligence-platform/src/features.py:67: Pandas4Warning: The 'verify_integrity' keyword in DataFrame.set_index is deprecated and will be removed in a future version. Directly check the result.index.is_unique instead.
      ).set_index("restaurant_id", verify_integrity=True)
    ok
    test_model_sizes (test_predictive_models.PredictiveModelTests.test_model_sizes) ... ok
    test_neural_parameter_count (test_predictive_models.PredictiveModelTests.test_neural_parameter_count) ... ok
    test_outcome_changes_do_not_change_features (test_predictive_models.PredictiveModelTests.test_outcome_changes_do_not_change_features) ... /workspaces/zomato-order-intelligence-platform/src/features.py:67: Pandas4Warning: The 'verify_integrity' keyword in DataFrame.set_index is deprecated and will be removed in a future version. Directly check the result.index.is_unique instead.
      ).set_index("restaurant_id", verify_integrity=True)
    /workspaces/zomato-order-intelligence-platform/src/features.py:67: Pandas4Warning: The 'verify_integrity' keyword in DataFrame.set_index is deprecated and will be removed in a future version. Directly check the result.index.is_unique instead.
      ).set_index("restaurant_id", verify_integrity=True)
    ok
    test_saved_cancellation_pipeline (test_predictive_models.PredictiveModelTests.test_saved_cancellation_pipeline) ... /workspaces/zomato-order-intelligence-platform/src/features.py:67: Pandas4Warning: The 'verify_integrity' keyword in DataFrame.set_index is deprecated and will be removed in a future version. Directly check the result.index.is_unique instead.
      ).set_index("restaurant_id", verify_integrity=True)
    ok
    test_saved_eta_pipeline (test_predictive_models.PredictiveModelTests.test_saved_eta_pipeline) ... /workspaces/zomato-order-intelligence-platform/src/features.py:67: Pandas4Warning: The 'verify_integrity' keyword in DataFrame.set_index is deprecated and will be removed in a future version. Directly check the result.index.is_unique instead.
      ).set_index("restaurant_id", verify_integrity=True)
    ok
    test_saved_neural_checkpoint (test_predictive_models.PredictiveModelTests.test_saved_neural_checkpoint) ... /workspaces/zomato-order-intelligence-platform/src/features.py:67: Pandas4Warning: The 'verify_integrity' keyword in DataFrame.set_index is deprecated and will be removed in a future version. Directly check the result.index.is_unique instead.
      ).set_index("restaurant_id", verify_integrity=True)
    ok
    test_smote_pipeline_order (test_predictive_models.PredictiveModelTests.test_smote_pipeline_order) ... ok
    test_threshold_search (test_predictive_models.PredictiveModelTests.test_threshold_search) ... ok
    test_unknown_restaurant_frequency (test_predictive_models.PredictiveModelTests.test_unknown_restaurant_frequency) ... /workspaces/zomato-order-intelligence-platform/src/features.py:67: Pandas4Warning: The 'verify_integrity' keyword in DataFrame.set_index is deprecated and will be removed in a future version. Directly check the result.index.is_unique instead.
      ).set_index("restaurant_id", verify_integrity=True)
    ok

    ----------------------------------------------------------------------
    Ran 17 tests in 0.983s

    OK

Part A source and partition files remained unchanged.

## Part B remediation and supplementary verification

Recorded: 2026-12-15T21:20:44.395720+05:30

The initial Part B acceptance audit returned 225 passed checks,
two failed checks and two review items.

Both failed checks originated in the audit implementation rather
than the trained estimators. Targeted remediation subsequently passed.

| Incident | Resolution | Evidence |
|---|---|---|
| INC-010 | Exclude FINAL from CV completeness checks | 24 ElasticNet configurations verified |
| INC-011 | Correct numeric parsing of the reported Gini value | Root Gini 0.1222916096 |
| INC-012 | Replace deprecated pandas index-integrity argument | Explicit uniqueness validation; prediction equivalence passed |
| INC-013 | Create an independently owned neural label tensor | Source corrected; training replay pending |

### Supplementary verification

| Check | Observed result |
|---|---|
| ETA prediction equivalence | Passed |
| Cancellation prediction equivalence | Passed |
| Highest-risk SHAP additivity error | 1.907348633e-06 |
| Median-risk SHAP additivity error | 2.384185791e-07 |
| Lowest-risk SHAP additivity error | 9.536743164e-07 |
| Original model artifacts | Four checksums preserved |
| Automated regression tests | 17 passed |
| Dependency compatibility | Passed |
| Part A data integrity | Preserved |

The original audit and supplementary remediation evidence are
retained separately. The full corrected audit was not rerun.

The neural training replay and final fresh-clone reproduction
remain outstanding. Statistical interpretation and source-code
review are required before final submission.

## GH-15: Part C execution verification

Executed: 2026-12-15T21:26:52.926581+05:30

Commands:

    PYTHONPATH=. python scripts/partC_customer_intelligence.py
    PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py' -v

Actual execution output:

    Part C: customer intelligence

    Segmentation
     k        wcss     dunn
     2 3587.042519 0.174048
     3  900.642647 0.334182
     4  811.790502 0.010842
     5  741.751326 0.013770
     6  702.148664 0.028165
     7  667.213076 0.028165
    Selected K: 3
    WCSS elbow K: 3
    Maximum Dunn K: 3
     segment  customers  monthly_orders  avg_order_value_inr  promo_share  late_night_share                                business_name                                                                recommended_action
           0        338        5.075976           647.267929     0.150118          0.401598            Premium late-night customers (S0) Schedule premium restaurant availability and targeted late-night delivery offers.
           1        842        3.063040           280.618480     0.100843          0.054454    Occasional value-conscious customers (S1)               Test low-minimum-order bundles and measured reactivation campaigns.
           2        620        9.007887           421.313806     0.450790          0.097419 Frequent promotion-responsive customers (S2)       Test frequency-based loyalty incentives with a controlled promotion budget.

    PCA
     component  explained_variance_ratio  cumulative_variance_ratio
             1                  0.534105                   0.534105
             2                  0.404573                   0.938679
             3                  0.033699                   0.972378
             4                  0.027622                   1.000000
     segment       PC1       PC2
           0  1.433960  2.230463
           1 -1.510578  0.039807
           2  1.269723 -1.270023
    Components for 95% variance: 3

    Anomaly detection
    Eligible anomaly truth: 120
    Excluded truth IDs: []
                     method  flagged  true_positives  false_positives  false_negatives  precision   recall       f1
                    Z-score      120             120                0                0   1.000000 1.000000 1.000000
                        IQR      156             120               36                0   0.769231 1.000000 0.869565
    Isolation Forest (0.01)      120             119                1                1   0.991667 0.991667 0.991667
     contamination  flagged  true_positives  false_positives  false_negatives  precision   recall       f1
             0.005       60              60                0               60   1.000000 0.500000 0.666667
             0.010      120             119                1                1   0.991667 0.991667 0.991667
             0.020      240             120              120                0   0.500000 1.000000 0.666667
    Preferred anomaly detector: Z-score
    Part A basket-value skewness: 10.57780076

    Recommendation evaluation
    Full matrix sparsity: 91.794167%
    Training ratings: 15755
    Held-out ratings: 3939
    Global-mean RMSE: 1.17510476
    Item-based RMSE: 1.00545019
    Relative RMSE improvement: 14.437399%
    User 1 recommendations: [(71, '2.469076'), (58, '2.343936'), (56, '2.288605'), (46, '2.282392'), (6, '2.278685')]
    User 2 recommendations: [(42, '4.781524'), (68, '4.723649'), (10, '4.698831'), (8, '4.680101'), (59, '4.644614')]
    User 3 recommendations: [(1, '4.000000'), (11, '4.000000'), (12, '4.000000'), (13, '4.000000'), (14, '4.000000')]
    Previously rated restaurants excluded: passed
    Recommendation ordering and tie-breaks: passed
    Original input checksums preserved
    Report: reports/partC_customer_intelligence.md
    Part C acceptance assertions passed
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
    Ran 24 tests in 1.004s

    OK

All 24 tests passed. Existing data, model artifacts, experiment records and dependency pins remained unchanged.

## GH-15: Independent acceptance audit

Recorded: 2026-12-15T21:34:49.554971+05:30

The independent Part C acceptance audit returned 200 passed checks,
zero failed checks and two interpretation review items.

| Verification | Observed result |
|---|---|
| Customer population | 1800 |
| Candidate cluster counts | K=2 through K=7 |
| Selected cluster count | 3 |
| Selected WCSS | 900.642647 |
| Selected Dunn index | 0.334182 |
| Segment membership | 338, 842, 620 |
| PCA variance retained by three components | 97.237793% |
| Cleaned anomaly evaluation population | 11960 |
| Eligible injected anomaly identifiers | 120 |
| Preferred anomaly detector | Z-score |
| Preferred detector F1 | 1.000000 |
| Observed rating records | 19694 |
| Training rating records | 15755 |
| Held-out rating records | 3939 |
| Full matrix sparsity | 91.79416667% |
| Global-mean RMSE | 1.17510476 |
| Item-based RMSE | 1.00545019 |
| Recommendation RMSE reduction | 14.437399% |
| Instructor reference recommendation lists | 3 of 3 matched |
| Independent held-out prediction verification | Passed |
| Automated regression tests | 24 passed |
| Prior data and model integrity | Preserved |

### Interpretation review

The Z-score detector correctly identifies all 120 injected anomalies
without false positives in the synthetic evaluation population.
The measured basket-value skewness of 10.57780076 indicates
susceptibility to mean and standard-deviation distortion.
Susceptibility to masking does not imply observed false negatives;
none occurred in this benchmark.

Both WCSS and the exact Dunn index support three customer clusters.
The segment names follow measured differences in purchase frequency,
basket value, promotion use and late-night ordering. The proposed
campaigns require controlled evaluation before operational use.

The first two principal components retain 93.867879% of variance.
Three components retain 97.237793%. PCA is a descriptive linear
projection and does not guarantee preservation of all business-
relevant distinctions.

No numerical remediation was indicated by the audit. Final academic
review and fresh-clone reproduction remain outstanding.

## GH-15R: Pre-Part-D engineering review

Recorded: 2026-12-16T20:38:54+05:30

- Passed checks: 225
- Failed checks: 0
- Review items: 5
- Evidence: `docs/partC_verification.md`
- Original checkpoint: `f032866aee431621b5889078d432374877662674`

The review preserves the original datasets, five analytical reports,
experiment register, dependency pins and four saved predictive artifacts.

Parts A and C have been replayed in an isolated checkout.
Saved predictive-model outputs have been independently recomputed.
The full Part B training replay remains outstanding.

## GH-16: Part D execution

Recorded: 2026-12-16T21:08:12+05:30

- language: local; Qwen/Qwen2.5-0.5B-Instruct; 7ae557604adf67be50417f59c2c2f167def9a775
- embedding: local; sentence-transformers/all-MiniLM-L6-v2; 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
- reranker: local; cross-encoder/ms-marco-MiniLM-L6-v2; 233902d25c440f23af6f7d6e94d2946bac0bee0a

Part D evaluation executed and wrote the assessment report.
The regression suite and dependency check completed successfully.

Existing Part A-C datasets, model files, experiment register,
source modules and reports remain unchanged.

Independent Part D acceptance audit and final reproduction
remain outstanding.

Human review: pending.

## Part D release acceptance

Analytical checkpoint: 225 checks passed, zero failures, five review observations. Saved A-C artifacts preserved. Current support result: 14/16 correct, 0 wrong, 8/8 unsupported refusals; eight current author-entered grades. Dependency lock verified. Full Part B training replay, commit-date requirement, repository visibility and final security inspection remain final-release checks.

## Part E automated acceptance

The cumulative regression suite, API contracts, data gates, model
gates and prediction gates passed.

Three deliberately invalid cases were correctly rejected.

Distribution drift, city-level fairness and request latency
were measured using the existing saved artifacts.

All six endpoints were exercised through the in-process ASGI
test client. The network-server readiness limitation and untested
Docker image are retained as final verification observations.

Parts A-D remain preserved at their published checkpoint.

## GH-18 documentation verification

Recorded: 2026-12-18T23:36:23+05:30

Consolidated the README, documented the implemented architecture and recorded submission readiness. Existing analytical models, reports and application source remain unchanged.

## GH-19E to GH-19H: Final engineering acceptance

Recorded: 2026-12-19T21:18:35.166336+05:30

- Protected analytical artifacts: 32 verified.
- Regression suite: 55 tests passed.
- Dependency consistency: passed.
- Learned answer-selection fit and threshold: reproduced.
- API contract: passed.
- Actual Uvicorn HTTP acceptance: passed.
- Docker build and HTTP acceptance: passed.
- Submission inventory: seven reports, four models, four prompts.

The independent training reproduction was previously completed
at checkpoint `a73c3409bde0998fd9ddad588031628ca38141cd`.

No predictive retraining, test-set tuning or replacement of
author-entered human grades was performed during consolidation.


# Final exact assessment review

Recorded: 2026-12-20T20:35:05.931557+05:30

## Part E exact assessment acceptance

### Passing and deliberately failing release gates

```text
$ PYTHONPATH=. python -m mlops.pipeline_gates
[PASS] Data-quality gate {"minority_share": 0.06542642140468227, "feature_counts": {"eta": {"engineered_features": 20, "estimator_features": 32}, "cancel": {"engineered_features": 20, "estimator_features": 38}}}
[PASS] Model gate {"baseline_rmse": 14.749624085190185, "eta_rmse": 4.920068737201279, "eta_improvement": 0.666427516472001, "eta_mae": 3.536703125771244, "cancel_prevalence": 0.06563545150501672, "cancel_average_precision": 0.3400593498495758, "cancel_threshold": 0.57}
[PASS] Output gate
ALL RELEASE GATES PASSED
Exit status: 0

$ PYTHONPATH=. python -m mlops.pipeline_gates --deliberate-failure
[FAIL] Release gate: eta: constant features: ['items']
Exit status: 1
```

### Prediction monitoring

| Metric | Value |
| --- | --- |
| total_predictions | 200 |
| total_errors | 0 |
| last_100_flag_share | 0.210000 |
| rolling_flag_count | 100 |
| latency_sample_count | 200 |
| p50_ms | 15.230918 |
| p95_ms | 23.280950 |
| p99_ms | 39.609788 |

| Endpoint | Requests | P50 ms | P95 ms | P99 ms |
| --- | --- | --- | --- | --- |
| /predict/eta | 100 | 17.946934 | 29.977524 | 35.650484 |
| /predict/cancel-risk | 100 | 18.243902 | 28.232202 | 44.706703 |
| Combined | 200 | 18.223225 | 29.393240 | 44.706703 |

### Twenty actual prediction log records

```json
{"timestamp": "2026-12-20T15:00:58.468132+00:00", "model_version": "b06e45f7dcb8", "endpoint": "/predict/eta", "prediction": 89.42607878868185, "confidence": 0.7712045181184571, "latency_ms": 412.420994, "status": 200}
{"timestamp": "2026-12-20T15:00:58.775617+00:00", "model_version": "3728f46b610a", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.8482632040977478, "flag": 1}, "confidence": 0.8482632040977478, "latency_ms": 302.815176, "status": 200}
{"timestamp": "2026-12-20T15:00:58.799973+00:00", "model_version": "b06e45f7dcb8", "endpoint": "/predict/eta", "prediction": 49.47339361121902, "confidence": 0.7712045181184571, "latency_ms": 20.790365, "status": 200}
{"timestamp": "2026-12-20T15:00:58.826338+00:00", "model_version": "3728f46b610a", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.21578004956245422, "flag": 0}, "confidence": 0.7842199504375458, "latency_ms": 23.22463, "status": 200}
{"timestamp": "2026-12-20T15:00:58.857095+00:00", "model_version": "b06e45f7dcb8", "endpoint": "/predict/eta", "prediction": 63.80819171341985, "confidence": 0.7712045181184571, "latency_ms": 27.453143, "status": 200}
{"timestamp": "2026-12-20T15:00:58.877176+00:00", "model_version": "3728f46b610a", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.09156867861747742, "flag": 0}, "confidence": 0.9084313213825226, "latency_ms": 16.878637, "status": 200}
{"timestamp": "2026-12-20T15:00:58.894455+00:00", "model_version": "b06e45f7dcb8", "endpoint": "/predict/eta", "prediction": 52.86143674867689, "confidence": 0.7712045181184571, "latency_ms": 14.728215, "status": 200}
{"timestamp": "2026-12-20T15:00:58.916082+00:00", "model_version": "3728f46b610a", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.3052380084991455, "flag": 0}, "confidence": 0.6947619915008545, "latency_ms": 18.665735, "status": 200}
{"timestamp": "2026-12-20T15:00:58.935549+00:00", "model_version": "b06e45f7dcb8", "endpoint": "/predict/eta", "prediction": 39.7250705245129, "confidence": 0.7712045181184571, "latency_ms": 16.195503, "status": 200}
{"timestamp": "2026-12-20T15:00:58.958619+00:00", "model_version": "3728f46b610a", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.1855105608701706, "flag": 0}, "confidence": 0.8144894391298294, "latency_ms": 19.402407, "status": 200}
{"timestamp": "2026-12-20T15:00:58.975819+00:00", "model_version": "b06e45f7dcb8", "endpoint": "/predict/eta", "prediction": 66.35969991007207, "confidence": 0.7712045181184571, "latency_ms": 14.067922, "status": 200}
{"timestamp": "2026-12-20T15:00:58.993768+00:00", "model_version": "3728f46b610a", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.25680020451545715, "flag": 0}, "confidence": 0.7431997954845428, "latency_ms": 15.195276, "status": 200}
{"timestamp": "2026-12-20T15:00:59.010746+00:00", "model_version": "b06e45f7dcb8", "endpoint": "/predict/eta", "prediction": 68.30728438237577, "confidence": 0.7712045181184571, "latency_ms": 13.985311, "status": 200}
{"timestamp": "2026-12-20T15:00:59.028130+00:00", "model_version": "3728f46b610a", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.4021540880203247, "flag": 0}, "confidence": 0.5978459119796753, "latency_ms": 14.549111, "status": 200}
{"timestamp": "2026-12-20T15:00:59.050205+00:00", "model_version": "b06e45f7dcb8", "endpoint": "/predict/eta", "prediction": 44.28374090914723, "confidence": 0.7712045181184571, "latency_ms": 18.939994, "status": 200}
{"timestamp": "2026-12-20T15:00:59.075170+00:00", "model_version": "3728f46b610a", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.6161218285560608, "flag": 1}, "confidence": 0.6161218285560608, "latency_ms": 16.354219, "status": 200}
{"timestamp": "2026-12-20T15:00:59.092076+00:00", "model_version": "b06e45f7dcb8", "endpoint": "/predict/eta", "prediction": 65.57476046169808, "confidence": 0.7712045181184571, "latency_ms": 13.837806, "status": 200}
{"timestamp": "2026-12-20T15:00:59.109458+00:00", "model_version": "3728f46b610a", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.317326158285141, "flag": 0}, "confidence": 0.682673841714859, "latency_ms": 14.507002, "status": 200}
{"timestamp": "2026-12-20T15:00:59.128186+00:00", "model_version": "b06e45f7dcb8", "endpoint": "/predict/eta", "prediction": 62.31128330775341, "confidence": 0.7712045181184571, "latency_ms": 15.671352, "status": 200}
{"timestamp": "2026-12-20T15:00:59.149473+00:00", "model_version": "3728f46b610a", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.6094450950622559, "flag": 1}, "confidence": 0.6094450950622559, "latency_ms": 18.165552, "status": 200}
```


## Standalone API assertions

```text

Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights:  69%|██████▉   | 71/103 [00:00<00:00, 488.83it/s]
Loading weights: 100%|██████████| 103/103 [00:00<00:00, 633.12it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights:  73%|███████▎  | 77/105 [00:00<00:00, 495.63it/s]
Loading weights: 100%|██████████| 105/105 [00:00<00:00, 584.93it/s]

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:02<12:43,  2.64s/it]
Loading weights:  33%|███▎      | 95/290 [00:02<00:04, 48.19it/s]
Loading weights:  49%|████▉     | 143/290 [00:03<00:02, 57.82it/s]
Loading weights:  60%|█████▉    | 173/290 [00:03<00:01, 60.40it/s]
Loading weights:  67%|██████▋   | 194/290 [00:03<00:01, 69.63it/s]
Loading weights:  73%|███████▎  | 213/290 [00:04<00:01, 69.35it/s]
Loading weights:  79%|███████▊  | 228/290 [00:04<00:00, 72.40it/s]
Loading weights:  83%|████████▎ | 241/290 [00:04<00:00, 75.55it/s]
Loading weights:  87%|████████▋ | 253/290 [00:04<00:00, 69.49it/s]
Loading weights:  91%|█████████ | 263/290 [00:04<00:00, 66.88it/s]
Loading weights:  94%|█████████▍| 272/290 [00:05<00:00, 55.76it/s]
Loading weights:  96%|█████████▌| 279/290 [00:05<00:00, 53.19it/s]
Loading weights: 100%|██████████| 290/290 [00:05<00:00, 53.28it/s]
[PASS] Welcome, exact health response and model information
[PASS] Five complete orders agree with offline pipelines within 1e-9
[PASS] Recommendation consistency
[PASS] Ticket classification contract
[PASS] Grounded answer, refusal and injection checks
[PASS] items=0 returns HTTP 422; invalid inputs and leakage rejected
ALL API CHECKS PASSED

Exit status: 0

```

## Uvicorn HTTP verification

```text
GET /health: {'status': 'ok'}
[PASS] HTTP readiness: uvicorn
[PASS] Welcome, exact health response and model information
[PASS] Five complete orders agree with offline pipelines within 1e-9
[PASS] Recommendation consistency
[PASS] Ticket classification contract
[PASS] Grounded answer, refusal and injection checks
[PASS] items=0 returns HTTP 422; invalid inputs and leakage rejected
ALL API CHECKS PASSED
{
  "transport": "uvicorn",
  "successful_endpoints": [
    "/",
    "/health",
    "/info",
    "/predict/cancel-risk",
    "/predict/eta",
    "/recommend",
    "/support/ask",
    "/support/triage"
  ],
  "status": "passed"
}

Exit status: 0

```

## Container verification

Docker image built and HTTP acceptance passed.

```text
GET /health: {'status': 'ok'}
[PASS] HTTP readiness: docker
[PASS] Welcome, exact health response and model information
[PASS] Five complete orders agree with offline pipelines within 1e-9
[PASS] Recommendation consistency
[PASS] Ticket classification contract
[PASS] Grounded answer, refusal and injection checks
[PASS] items=0 returns HTTP 422; invalid inputs and leakage rejected
ALL API CHECKS PASSED
{
  "transport": "docker",
  "successful_endpoints": [
    "/",
    "/health",
    "/info",
    "/predict/cancel-risk",
    "/predict/eta",
    "/recommend",
    "/support/ask",
    "/support/triage"
  ],
  "status": "passed"
}

Exit status: 0

```

Container build command:

    docker build -t order-intelligence-gh20:20261220_202203 .

Container execution is performed by `scripts/partE_verify_transport.py docker`, which starts and removes the temporary API container.

## Final assessment evidence clarification

### Human oversight and cost reconciliation

The frozen intervention boundaries are 0.57 and 0.73.
They remain unchanged from the published acceptance run.

| Action | Orders | Orders per 1000 | FP | FN | Cost INR/1000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| No action | 1940 | 811.04 | 0 | 59 | 2959.87 |
| Confirmation message | 255 | 106.61 | 220 | 0 | 1379.60 |
| Human support call | 197 | 82.36 | 134 | 0 | 840.30 |

Total classification cost: INR 5179.77 per 1000 orders.

The calculation uses the Part B assumptions of INR 120 per
false negative and INR 15 per false positive. The denominator
is the full held-out evaluation population.

These are classification-cost estimates, not measured message
delivery costs, staffing costs or causal intervention savings.
Actual intervention effectiveness requires operational evaluation.
The thresholds were not changed using these held-out results.

### Privacy and monitoring

Prediction logs omit entity identifiers rather than replacing
them with persistent pseudonyms. Aggregate latency and prediction
monitoring do not require customer-level identification, and
persistent pseudonyms would retain linkage risk.

The ETA confidence value is an error-based proxy, not an
individual prediction interval. Cancellation scores have not
been established as calibrated probabilities.

The 200-request benchmark measures sequential test-client
performance, not concurrent production throughput.

### API contract

The six assessed endpoints retain their required names and
response contracts. Recommendation and triage endpoints are
additional interfaces, not substitutes for assessed endpoints.

### Reproducing the verified container

The independent release run built the following image and
successfully exercised its HTTP interfaces.

```bash
docker build -t order-intelligence-gh20:20261220_202203 .
```

The equivalent manual container invocation is:

```bash
docker run --rm -p 127.0.0.1:8000:8000 -e OMP_NUM_THREADS=2 -e TOKENIZERS_PARALLELISM=false order-intelligence-gh20:20261220_202203
```

In a separate terminal:

```bash
curl --fail http://127.0.0.1:8000/health
```

Recorded health response: `{"status": "ok"}`.

The completed transport verification used
`scripts/partE_verify_transport.py` with a temporary local port.
The fixed-port command above is its manual equivalent.

No model, threshold, dataset or analytical report was changed
during this documentation refinement.

## Reproduction check — 2026-12-20 21:01 IST

Revision evaluated: `2e749777bcd18782b51df0b7b81f720cfa3154d3`.

All 55 regression tests passed. Dependency consistency,
release gates and API tests were checked again using the
existing environment. The deliberate constant-feature
failure returned a non-zero exit status.

Saved model predictions were finite and within their
required output domains. ETA improvement, cancellation
average precision and the experiment log were reconciled
against the frozen model artifacts. The intervention
thresholds and classification-cost assumptions were unchanged.

The seven assessment reports, four model artifacts and
four prompt files remain intact. No dataset, fitted model,
application source or analytical result was modified.

The earlier independent reproduction evidence and
documented evaluation limitations remain applicable.

## Reproduction check — 2026-12-20 21:09 IST

Revision evaluated: `dce1adf52ce66a2d90fc88ee049befe9e46704ad`.

The tracked inventory contains 101 files.
All 41 Python files were parsed and compiled.
CSV row structure, JSON parsing and model artifact sizes were checked.

Dependency consistency, 55 regression tests, release gates and
API tests passed. The deliberate constant-feature failure returned
the expected non-zero exit status.

ETA RMSE was 4.920069 minutes, representing a
66.64% improvement over the mean baseline.
Cancellation average precision was
0.340059.

The intervention cost reconciled to INR
5179.77 per 1000 orders under
the stated classification-cost assumptions.

Documentation formatting was inspected separately from technical
content. Datasets, fitted models, analytical reports and Python
source files were preserved.

The previously documented independent review, evaluation
limitations and genuine commit chronology remain applicable.
