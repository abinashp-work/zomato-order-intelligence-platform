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

Command: `.venv/bin/python scripts/verify_environment.py`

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
