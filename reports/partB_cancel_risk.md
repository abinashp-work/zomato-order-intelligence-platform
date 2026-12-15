# Part B2 — Cancellation-risk classification

## 9. Problem and class imbalance

The positive class is cancelled=1. Precision-recall AUC is represented by average precision throughout the classification and neural stages.

| Partition | Completed | Cancelled | Positive rate |
| --- | --- | --- | --- |
| Training | 8942 | 626 | 0.065426421 |
| Test | 2235 | 157 | 0.065635452 |

Never-cancelled dummy accuracy: 0.934365.

No-skill PR-AUC: 0.065635.

Accuracy is dominated by the majority class and ROC-AUC does not directly expose how many flagged orders are false positives. Precision-recall analysis focuses on retrieval quality for the rare positive class.

## 10. Leakage evidence

| Logistic model | Test ROC-AUC |
| --- | --- |
| Deliberately leaky | 0.9979766 |
| Leak-free | 0.80667721 |

Refund status and realised delivery duration arise after the order-time decision. The deliberately leaky experiment is reporting-only and is never a candidate.

| Column | Decision and availability |
| --- | --- |
| order_id | Identifier without a stable predictive interpretation. |
| customer_id | Excluded to limit identity memorisation. |
| restaurant_id | Replaced by frequency and restaurant attributes. |
| order_ts | Replaced by hour, peak and cyclical features. |
| delivery_time_min | ETA target; unavailable at order time. |
| cancelled | Classification target; unknown at order time. |
| refund_issued | Post-outcome information; direct leakage risk. |
| is_value_outlier | Excluded to avoid precomputed transformation dependence. |
| prep_time_min | Retained under the assumption that an estimated preparation time is supplied at prediction time. |
| rider_load | Retained under the assumption that current rider workload is available from dispatch telemetry. |

## 11. Logistic regression

| Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost INR/1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.5 | 2229 | 6 | 143 | 14 | 0.7 | 0.089171975 | 0.15819209 | 7211.5385 |
| Weighted logistic regression | 0.5 | 1656 | 579 | 44 | 113 | 0.1632948 | 0.71974522 | 0.26619552 | 5838.2107 |

Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2PR/(P+R). Manual calculations match sklearn within 1e-12.

| Order | Predicted probability | Class at 0.5 |
| --- | --- | --- |
| 100376 | 0.0202512 | 0 |
| 105045 | 0.18989254 | 0 |
| 105272 | 0.011864217 | 0 |
| 104708 | 0.0067665297 | 0 |
| 101619 | 0.54125297 | 1 |

## 12. Stratified cross-validation

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | PR-AUC SD |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.46086691 | 0.047898413 | 0.086546367 | 0.26216175 | 0.77986174 | 0.037992821 |
| Weighted logistic regression | 0.15262937 | 0.68217143 | 0.24936934 | 0.24987139 | 0.77724516 | 0.033204995 |
| SMOTE logistic regression | 0.15536019 | 0.68379683 | 0.25313991 | 0.2497143 | 0.7751617 | 0.030155425 |
| Weighted random forest | 0.20082534 | 0.5143619 | 0.28852852 | 0.25341238 | 0.77136578 | 0.033970573 |
| Weighted XGBoost | 0.16822418 | 0.64219683 | 0.2664843 | 0.26751697 | 0.78134676 | 0.029369125 |

All approaches use the same stratified five-fold partition with seed 42. SMOTE is placed after preprocessing inside an imblearn pipeline and runs only during fitting. Fractional synthetic dummy features are a limitation of ordinary SMOTE.

XGBoost scale_pos_weight: 14.28434505.

Selected by highest mean CV PR-AUC: Weighted XGBoost.

The leading two approaches differ by less than one standard deviation of the winner's fold scores; the ranking is a near-tie.

## 13. Decision tree and pruning

| Tree | Training PR-AUC | Test PR-AUC | Gap |
| --- | --- | --- | --- |
| Unrestricted | 1 | 0.081411122 | 0.91858888 |
| Pruned | 0.21500367 | 0.21433575 | 0.00066791822 |

Manual root Gini: 0.1222916096. Library root Gini: 0.1222916096. Assertion passed within 1e-9.

Change in train-test PR-AUC gap: -0.91792096.

Pruned tree rules:

    |--- num__distance_km <= 1.52
    |   |--- cat__payment_mode_cod <= 0.50
    |   |   |--- num__order_value_inr <= 0.02
    |   |   |   |--- num__rider_load <= 0.36
    |   |   |   |   |--- class: 0
    |   |   |   |--- num__rider_load >  0.36
    |   |   |   |   |--- class: 0
    |   |   |--- num__order_value_inr >  0.02
    |   |   |   |--- num__rider_load <= 1.07
    |   |   |   |   |--- class: 0
    |   |   |   |--- num__rider_load >  1.07
    |   |   |   |   |--- class: 0
    |   |--- cat__payment_mode_cod >  0.50
    |   |   |--- num__rider_load <= 1.78
    |   |   |   |--- num__order_value_inr <= 0.05
    |   |   |   |   |--- class: 0
    |   |   |   |--- num__order_value_inr >  0.05
    |   |   |   |   |--- class: 0
    |   |   |--- num__rider_load >  1.78
    |   |   |   |--- num__order_value_inr <= -0.10
    |   |   |   |   |--- class: 0
    |   |   |   |--- num__order_value_inr >  -0.10
    |   |   |   |   |--- class: 1
    |--- num__distance_km >  1.52
    |   |--- num__rider_load <= 0.36
    |   |   |--- cat__payment_mode_cod <= 0.50
    |   |   |   |--- num__order_value_inr <= -0.00
    |   |   |   |   |--- class: 0
    |   |   |   |--- num__order_value_inr >  -0.00
    |   |   |   |   |--- class: 0
    |   |   |--- cat__payment_mode_cod >  0.50
    |   |   |   |--- num__order_value_inr <= -0.16
    |   |   |   |   |--- class: 0
    |   |   |   |--- num__order_value_inr >  -0.16
    |   |   |   |   |--- class: 0
    |   |--- num__rider_load >  0.36
    |   |   |--- num__order_value_inr <= -0.16
    |   |   |   |--- num__prep_time_min <= 0.01
    |   |   |   |   |--- class: 0
    |   |   |   |--- num__prep_time_min >  0.01
    |   |   |   |   |--- class: 0
    |   |   |--- num__order_value_inr >  -0.16
    |   |   |   |--- num__hour_cos <= -1.08
    |   |   |   |   |--- class: 0
    |   |   |   |--- num__hour_cos >  -1.08
    |   |   |   |   |--- class: 0

## 14. Cost-sensitive threshold

False negatives cost INR 120 and false positives cost INR 15. Cost per 1,000 orders equals 1000 × (120 FN + 15 FP) / n.

Selected OOF threshold: 0.57.

OOF cost per 1,000 orders: INR 5584.24.

### Full training OOF threshold sweep

| Threshold | Precision | Recall | FN | FP | Cost INR/1000 |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 0.066390041 | 0.99680511 | 2 | 8775 | 13781.877 |
| 0.06 | 0.067292138 | 0.99680511 | 2 | 8649 | 13584.344 |
| 0.07 | 0.068171854 | 0.99361022 | 4 | 8502 | 13378.972 |
| 0.08 | 0.069261655 | 0.99201278 | 5 | 8345 | 13145.38 |
| 0.09 | 0.070364897 | 0.98881789 | 7 | 8178 | 12908.654 |
| 0.1 | 0.07137883 | 0.98242812 | 11 | 8001 | 12681.334 |
| 0.11 | 0.072575848 | 0.97444089 | 16 | 7795 | 12421.091 |
| 0.12 | 0.073898223 | 0.96964856 | 19 | 7607 | 12163.984 |
| 0.13 | 0.075582853 | 0.96325879 | 23 | 7375 | 11850.439 |
| 0.14 | 0.076814568 | 0.95686901 | 27 | 7199 | 11624.686 |
| 0.15 | 0.078005788 | 0.94728435 | 33 | 7009 | 11402.069 |
| 0.16 | 0.079848423 | 0.94249201 | 36 | 6799 | 11110.472 |
| 0.17 | 0.081948904 | 0.93769968 | 39 | 6576 | 10798.495 |
| 0.18 | 0.083703598 | 0.93290735 | 42 | 6393 | 10549.227 |
| 0.19 | 0.085845154 | 0.92811502 | 45 | 6187 | 10263.901 |
| 0.2 | 0.088136627 | 0.92332268 | 48 | 5980 | 9977.0067 |
| 0.21 | 0.090537567 | 0.9201278 | 50 | 5786 | 9697.9515 |
| 0.22 | 0.092977893 | 0.91373802 | 54 | 5580 | 9425.1672 |
| 0.23 | 0.094782755 | 0.90255591 | 61 | 5396 | 9224.4983 |
| 0.24 | 0.096439682 | 0.8913738 | 68 | 5228 | 9048.913 |
| 0.25 | 0.098448368 | 0.88178914 | 74 | 5055 | 8852.9473 |
| 0.26 | 0.10081091 | 0.87380192 | 79 | 4879 | 8639.7366 |
| 0.27 | 0.10325157 | 0.86741214 | 83 | 4716 | 8434.3645 |
| 0.28 | 0.10555337 | 0.85623003 | 90 | 4542 | 8249.3729 |
| 0.29 | 0.10838446 | 0.84664537 | 96 | 4360 | 8039.2977 |
| 0.3 | 0.11111111 | 0.83865815 | 101 | 4200 | 7851.1706 |
| 0.31 | 0.11421708 | 0.83546326 | 103 | 4056 | 7650.5017 |
| 0.32 | 0.11670789 | 0.82907348 | 107 | 3928 | 7500 |
| 0.33 | 0.11901441 | 0.81789137 | 114 | 3790 | 7371.4465 |
| 0.34 | 0.12184571 | 0.80990415 | 119 | 3654 | 7220.9448 |
| 0.35 | 0.12391788 | 0.80031949 | 125 | 3542 | 7120.6104 |
| 0.36 | 0.12634546 | 0.78753994 | 133 | 3409 | 7012.4373 |
| 0.37 | 0.12828601 | 0.77955272 | 138 | 3316 | 6929.3478 |
| 0.38 | 0.13176407 | 0.77795527 | 139 | 3209 | 6774.143 |
| 0.39 | 0.1352711 | 0.77316294 | 142 | 3094 | 6631.4799 |
| 0.4 | 0.13811037 | 0.76357827 | 148 | 2983 | 6532.7132 |
| 0.41 | 0.14110979 | 0.75559105 | 153 | 2879 | 6432.3788 |
| 0.42 | 0.14334471 | 0.73801917 | 164 | 2761 | 6385.347 |
| 0.43 | 0.14464802 | 0.71884984 | 176 | 2661 | 6379.0761 |
| 0.44 | 0.14777999 | 0.71246006 | 180 | 2572 | 6289.7157 |
| 0.45 | 0.15039397 | 0.70127796 | 187 | 2480 | 6233.2776 |
| 0.46 | 0.15554763 | 0.69648562 | 190 | 2367 | 6093.75 |
| 0.47 | 0.15959821 | 0.68530351 | 197 | 2259 | 6012.2283 |
| 0.48 | 0.16265528 | 0.66932907 | 207 | 2157 | 5977.7383 |
| 0.49 | 0.16512284 | 0.65495208 | 216 | 2073 | 5958.9256 |
| 0.5 | 0.16834171 | 0.64217252 | 224 | 1986 | 5922.8679 |
| 0.51 | 0.17319408 | 0.63578275 | 228 | 1900 | 5838.2107 |
| 0.52 | 0.17730173 | 0.62140575 | 237 | 1805 | 5802.153 |
| 0.53 | 0.18032015 | 0.61182109 | 243 | 1741 | 5777.0694 |
| 0.54 | 0.18444227 | 0.60223642 | 249 | 1667 | 5736.3085 |
| 0.55 | 0.19086711 | 0.5942492 | 254 | 1577 | 5657.9222 |
| 0.56 | 0.19551282 | 0.58466454 | 260 | 1506 | 5621.8645 |
| 0.57 | 0.20112045 | 0.57348243 | 267 | 1426 | 5584.2391 |
| 0.58 | 0.20341981 | 0.55111821 | 281 | 1351 | 5642.245 |
| 0.59 | 0.20911361 | 0.53514377 | 291 | 1267 | 5635.9741 |
| 0.6 | 0.21325459 | 0.51916933 | 301 | 1199 | 5654.7868 |
| 0.61 | 0.21998612 | 0.50638978 | 309 | 1124 | 5637.5418 |
| 0.62 | 0.2201902 | 0.48083067 | 325 | 1066 | 5747.2826 |
| 0.63 | 0.23017107 | 0.47284345 | 330 | 990 | 5690.8445 |
| 0.64 | 0.23553382 | 0.46166134 | 337 | 938 | 5697.1154 |
| 0.65 | 0.23829787 | 0.44728435 | 346 | 895 | 5742.5794 |
| 0.66 | 0.24057451 | 0.42811502 | 358 | 846 | 5816.2625 |
| 0.67 | 0.24666667 | 0.41373802 | 367 | 791 | 5842.9139 |
| 0.68 | 0.25458248 | 0.39936102 | 376 | 732 | 5863.2943 |
| 0.69 | 0.26096491 | 0.38019169 | 388 | 674 | 5922.8679 |
| 0.7 | 0.26832151 | 0.36261981 | 399 | 619 | 5974.6028 |
| 0.71 | 0.2754717 | 0.34984026 | 407 | 576 | 6007.5251 |
| 0.72 | 0.29355281 | 0.34185304 | 412 | 515 | 5974.6028 |
| 0.73 | 0.30746269 | 0.32907348 | 420 | 464 | 5994.9833 |
| 0.74 | 0.30932897 | 0.30191693 | 437 | 422 | 6142.3495 |
| 0.75 | 0.31777379 | 0.2827476 | 449 | 380 | 6227.0067 |
| 0.76 | 0.31663327 | 0.25239617 | 468 | 341 | 6404.1597 |
| 0.77 | 0.33780761 | 0.24121406 | 475 | 296 | 6421.4047 |
| 0.78 | 0.35308642 | 0.2284345 | 483 | 262 | 6468.4365 |
| 0.79 | 0.37431694 | 0.21884984 | 489 | 229 | 6491.9523 |
| 0.8 | 0.37846154 | 0.19648562 | 503 | 202 | 6625.209 |
| 0.81 | 0.37943262 | 0.17092652 | 519 | 175 | 6783.5493 |
| 0.82 | 0.39506173 | 0.15335463 | 530 | 147 | 6877.6129 |
| 0.83 | 0.41121495 | 0.14057508 | 538 | 126 | 6945.0251 |
| 0.84 | 0.46285714 | 0.12939297 | 545 | 94 | 6982.6505 |
| 0.85 | 0.47651007 | 0.11341853 | 555 | 78 | 7082.9849 |
| 0.86 | 0.52845528 | 0.10383387 | 561 | 58 | 7126.8813 |
| 0.87 | 0.57142857 | 0.089456869 | 570 | 42 | 7214.6739 |
| 0.88 | 0.62162162 | 0.073482428 | 580 | 28 | 7318.1438 |
| 0.89 | 0.68 | 0.054313099 | 592 | 16 | 7449.8328 |
| 0.9 | 0.65853659 | 0.04313099 | 599 | 14 | 7534.49 |
| 0.91 | 0.625 | 0.031948882 | 606 | 12 | 7619.1472 |
| 0.92 | 0.6 | 0.019169329 | 614 | 8 | 7713.2107 |
| 0.93 | 0.44444444 | 0.0063897764 | 622 | 5 | 7808.842 |
| 0.94 | 0.5 | 0.0047923323 | 623 | 3 | 7818.2483 |
| 0.95 | 0.66666667 | 0.0031948882 | 624 | 1 | 7827.6547 |

### Fixed-threshold test evaluation

| Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost INR/1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Weighted XGBoost | 0.57 | 1881 | 354 | 59 | 98 | 0.21681416 | 0.62420382 | 0.32183908 | 5179.7659 |
| Weighted XGBoost | 0.5 | 1739 | 496 | 50 | 107 | 0.1774461 | 0.68152866 | 0.28157895 | 5618.7291 |

Held-out PR-AUC: 0.34005935.

Held-out ROC-AUC: 0.79837558.

Threshold tuning uses training out-of-fold probabilities only. Equal-cost ties favour recall.

## 15. TreeSHAP explanation

Explanations are for the weighted XGBoost model. If it is not the selected serving model, it is a separate explanatory challenger.

### Global importance

| Transformed feature | Mean absolute SHAP |
| --- | --- |
| num__rider_load | 0.45352224 |
| num__order_value_inr | 0.41081664 |
| cat__payment_mode_cod | 0.40742573 |
| num__distance_km | 0.40285623 |
| num__promo_used | 0.20662761 |

Global importance uses a deterministic sample of 1,000 test orders for reporting only.

### Local explanations

| Order risk | Order ID | Probability | Base margin | Top signed contributions | Reconstructed margin | Raw model margin |
| --- | --- | --- | --- | --- | --- | --- |
| Highest risk | 107570 | 0.94851863 | 0.056305408 | num__distance_km: +0.880412; cat__weather_heavy_rain: +0.718452; cat__payment_mode_cod: +0.507126 | 2.9136834 | 2.9136815 |
| Median risk | 102624 | 0.29580489 | 0.056305408 | num__distance_km: -0.400936; num__rider_load: +0.369591; cat__payment_mode_cod: -0.344276 | -0.86735564 | -0.86735541 |
| Lowest risk | 100533 | 0.020354601 | 0.056305408 | num__order_value_inr: -1.213710; num__rider_load: -0.957159; num__restaurant_rating: -0.643553 | -3.8738847 | -3.8738837 |

Highest risk: num__distance_km raises the estimated cancellation risk most strongly among the displayed features; the model probability is 94.85%.

Median risk: num__distance_km reduces the estimated cancellation risk most strongly among the displayed features; the model probability is 29.58%.

Lowest risk: num__order_value_inr reduces the estimated cancellation risk most strongly among the displayed features; the model probability is 2.04%.

All three additivity checks pass within 1e-4. SHAP values explain raw log-odds, not probability.

## 16. Saved artifacts

Pipeline SHA-256: `3728f46b610ac3e2a58e1dca21b26c541846368d073724d5ab4022063e9232b5`.

Pipeline size: 55,150 bytes.

Threshold file: cancel_threshold.json; threshold=0.57.

Five-row reload prediction equivalence passed. Only trusted locally generated artifacts may be loaded.

The synthetic cancellation rates and business-cost inputs require validation before real operational use. Resampling and class weighting may alter probability calibration; cost-based thresholds are not evidence that the resulting scores are calibrated probabilities.
