# Part B1 — Delivery-time regression

## 1. Problem definition

Predict delivery_time_min at order time. The primary metric is RMSE in minutes. The baseline predicts the training mean. The target is a reduction of at least 30%.

## 2. Features and leakage

| Column | Decision and availability |
| --- | --- |
| order_id | Identifier without a stable predictive interpretation. |
| customer_id | Excluded to limit identity memorisation. |
| restaurant_id | Replaced by frequency and restaurant attributes. |
| order_ts | Replaced by hour, peak and cyclical features. |
| delivery_time_min | ETA target; unavailable at order time. |
| cancelled | Cancellation outcome; unavailable at order time. |
| refund_issued | Post-outcome information; direct leakage risk. |
| is_value_outlier | Excluded to avoid precomputed transformation dependence. |
| prep_time_min | Retained under the assumption that an estimated preparation time is supplied at prediction time. |
| rider_load | Retained under the assumption that current rider workload is available from dispatch telemetry. |

Frequency counts use only training orders, contain no target information and are embedded in the transformer. Imputation, scaling and category encoding are fitted within each estimator pipeline.

The preparation-time assumption requires an estimate available before delivery, not a realised future duration.

Linear design rank including intercept: 33/33.

## 3. Linear and distance-based models

| Coefficient | Value | Interpretation |
| --- | --- | --- |
| cat__weather_heavy_rain | 14.251379 | Minutes relative to clear. |
| num__distance_km | 11.068937 | Minutes per one training standard deviation. |
| cat__weather_rain | 6.0976673 | Minutes relative to clear. |

| Category | Reference |
| --- | --- |
| city | Bengaluru |
| weather | clear |
| payment_mode | card |
| cuisine | Biryani |
| price_tier | 1 |
| distance_band | long |

Selected KNN parameters: {'model__n_neighbors': 13}.

## 4. Regularisation

| Model | Chosen parameters |
| --- | --- |
| Ridge | {"model__alpha": 1.9306977288832496} |
| Lasso | {"model__alpha": 0.005179474679231213} |
| ElasticNet | {"model__alpha": 0.005179474679231213, "model__l1_ratio": 0.8} |

Lasso zero coefficients: 4.

Zeroed features: num__hour, num__rain_distance, cat__city_Mumbai, cat__cuisine_Pizza

L1 regularisation can create exact zeros because its penalty is non-differentiable at zero. L2 regularisation continuously shrinks coefficients without generally setting them exactly to zero. A zeroed dummy has the same fitted contribution as its reference category.

## 5. Tree ensembles

| Random forest measure | Value |
| --- | --- |
| OOB R-squared | 0.86549076 |
| Validation R-squared | 0.86221167 |
| Validation RMSE | 5.311092 |
| Test R-squared; reporting only | 0.8611986 |

### Impurity importance

| Feature | Importance |
| --- | --- |
| num__distance_km | 0.67994221 |
| num__prep_time_min | 0.15031927 |
| num__rain_distance | 0.059221926 |
| num__rider_load | 0.02455603 |
| num__peak_hour | 0.023390793 |

### Permutation importance

| Feature | RMSE increase |
| --- | --- |
| num__distance_km | 10.205059 |
| num__prep_time_min | 3.3662538 |
| num__rain_distance | 1.5005265 |
| num__peak_hour | 0.71425897 |
| num__rider_load | 0.67427392 |

Impurity importance can favour features with many split opportunities. Permutation importance measures validation performance deterioration and can be diluted by correlated predictors.

XGBoost early stopping best iteration: 119; final tree count: 120; validation RMSE: 4.906463.

## 6. Validation and experiment tracking

Five-fold shuffled CV with seed 42 selects configurations within each tuned family. The common 80/20 ETA validation split compares candidates. Early stopping is restricted to the separate XGBoost validation fit. The selected model is refitted on the entire training partition.

### KNN search

| Parameters | CV RMSE mean | CV RMSE SD | Validation RMSE |
| --- | --- | --- | --- |
| {"model__n_neighbors": 3} | 7.6419674 | 0.16229328 | 7.5887669 |
| {"model__n_neighbors": 5} | 7.2194379 | 0.18942497 | 7.2599192 |
| {"model__n_neighbors": 7} | 7.0253926 | 0.21093692 | 7.0631909 |
| {"model__n_neighbors": 9} | 6.934473 | 0.2102184 | 6.9746334 |
| {"model__n_neighbors": 11} | 6.8993875 | 0.21849559 | 6.8910639 |
| {"model__n_neighbors": 13} | 6.8944315 | 0.22621979 | 6.8779902 |
| {"model__n_neighbors": 15} | 6.8992695 | 0.21890433 | 6.8720941 |
| {"model__n_neighbors": 17} | 6.9005656 | 0.23158895 | 6.8464601 |
| {"model__n_neighbors": 19} | 6.9013166 | 0.22437154 | 6.8174602 |
| {"model__n_neighbors": 21} | 6.9089427 | 0.22088848 | 6.7971118 |
| {"model__n_neighbors": 23} | 6.9235961 | 0.23228552 | 6.8111786 |
| {"model__n_neighbors": 25} | 6.9397612 | 0.23425552 | 6.8242971 |
| {"model__n_neighbors": 27} | 6.9493138 | 0.23544781 | 6.8242352 |
| {"model__n_neighbors": 29} | 6.968535 | 0.22597947 | 6.8424895 |
| {"model__n_neighbors": 31} | 6.983906 | 0.22814099 | 6.8622931 |

### Ridge search

| Parameters | CV RMSE mean | CV RMSE SD | Validation RMSE |
| --- | --- | --- | --- |
| {"model__alpha": 0.0001} | 4.7938526 | 0.14652174 | 4.7894745 |
| {"model__alpha": 0.0007196856730011522} | 4.7938526 | 0.14652183 | 4.7894742 |
| {"model__alpha": 0.005179474679231213} | 4.7938524 | 0.14652248 | 4.7894722 |
| {"model__alpha": 0.03727593720314938} | 4.793851 | 0.14652715 | 4.7894581 |
| {"model__alpha": 0.2682695795279725} | 4.7938421 | 0.14656077 | 4.7893572 |
| {"model__alpha": 1.9306977288832496} | 4.7938257 | 0.14680263 | 4.7886828 |
| {"model__alpha": 13.89495494373136} | 4.7958992 | 0.14852398 | 4.7862282 |
| {"model__alpha": 100.0} | 4.8647555 | 0.15813264 | 4.831345 |

### Lasso search

| Parameters | CV RMSE mean | CV RMSE SD | Validation RMSE |
| --- | --- | --- | --- |
| {"model__alpha": 0.0001} | 4.7937913 | 0.1465428 | 4.7893491 |
| {"model__alpha": 0.0007196856730011522} | 4.7934691 | 0.14670469 | 4.7885794 |
| {"model__alpha": 0.005179474679231213} | 4.7920114 | 0.14771303 | 4.7838712 |
| {"model__alpha": 0.03727593720314938} | 4.7967834 | 0.15123071 | 4.7761405 |
| {"model__alpha": 0.2682695795279725} | 5.1531521 | 0.17461208 | 5.1018962 |
| {"model__alpha": 1.9306977288832496} | 6.9339537 | 0.16297477 | 6.9683402 |
| {"model__alpha": 13.89495494373136} | 14.555099 | 0.29125115 | 14.309301 |
| {"model__alpha": 100.0} | 14.555099 | 0.29125115 | 14.309301 |

### ElasticNet search

| Parameters | CV RMSE mean | CV RMSE SD | Validation RMSE |
| --- | --- | --- | --- |
| {"model__alpha": 0.0001, "model__l1_ratio": 0.2} | 4.7938198 | 0.14661508 | 4.7891854 |
| {"model__alpha": 0.0001, "model__l1_ratio": 0.5} | 4.7938079 | 0.14658791 | 4.7892457 |
| {"model__alpha": 0.0001, "model__l1_ratio": 0.8} | 4.7937976 | 0.14656098 | 4.7893074 |
| {"model__alpha": 0.0007196856730011522, "model__l1_ratio": 0.2} | 4.7938824 | 0.14719507 | 4.7876918 |
| {"model__alpha": 0.0007196856730011522, "model__l1_ratio": 0.5} | 4.7936703 | 0.14701364 | 4.7879651 |
| {"model__alpha": 0.0007196856730011522, "model__l1_ratio": 0.8} | 4.7935307 | 0.14683005 | 4.7883181 |
| {"model__alpha": 0.005179474679231213, "model__l1_ratio": 0.2} | 4.8044073 | 0.15117356 | 4.788143 |
| {"model__alpha": 0.005179474679231213, "model__l1_ratio": 0.5} | 4.7977729 | 0.14992903 | 4.7845798 |
| {"model__alpha": 0.005179474679231213, "model__l1_ratio": 0.8} | 4.7934019 | 0.14847742 | 4.7832571 |
| {"model__alpha": 0.03727593720314938, "model__l1_ratio": 0.2} | 4.9979329 | 0.16558723 | 4.9440858 |
| {"model__alpha": 0.03727593720314938, "model__l1_ratio": 0.5} | 4.9228717 | 0.16372933 | 4.876495 |
| {"model__alpha": 0.03727593720314938, "model__l1_ratio": 0.8} | 4.8412831 | 0.15850203 | 4.8055494 |
| {"model__alpha": 0.2682695795279725, "model__l1_ratio": 0.2} | 5.7995062 | 0.17215692 | 5.6840165 |
| {"model__alpha": 0.2682695795279725, "model__l1_ratio": 0.5} | 5.5905872 | 0.17041414 | 5.4945141 |
| {"model__alpha": 0.2682695795279725, "model__l1_ratio": 0.8} | 5.3550814 | 0.17066893 | 5.2856521 |
| {"model__alpha": 1.9306977288832496, "model__l1_ratio": 0.2} | 9.3329507 | 0.22593445 | 9.1528937 |
| {"model__alpha": 1.9306977288832496, "model__l1_ratio": 0.5} | 8.7520529 | 0.21105095 | 8.6050927 |
| {"model__alpha": 1.9306977288832496, "model__l1_ratio": 0.8} | 7.8198302 | 0.18396816 | 7.7495662 |
| {"model__alpha": 13.89495494373136, "model__l1_ratio": 0.2} | 13.729405 | 0.28027322 | 13.506999 |
| {"model__alpha": 13.89495494373136, "model__l1_ratio": 0.5} | 14.123196 | 0.28517264 | 13.898241 |
| {"model__alpha": 13.89495494373136, "model__l1_ratio": 0.8} | 14.500424 | 0.30459124 | 14.242163 |
| {"model__alpha": 100.0, "model__l1_ratio": 0.2} | 14.555099 | 0.29125115 | 14.309301 |
| {"model__alpha": 100.0, "model__l1_ratio": 0.5} | 14.555099 | 0.29125115 | 14.309301 |
| {"model__alpha": 100.0, "model__l1_ratio": 0.8} | 14.555099 | 0.29125115 | 14.309301 |

### XGBoost search

| Parameters | CV RMSE mean | CV RMSE SD | Validation RMSE |
| --- | --- | --- | --- |
| {"model__colsample_bytree": 0.8123620356542087, "model__learning_rate": 0.14383928830123952, "model__max_depth": 4, "model__min_child_weight": 8, "model__subsample": 0.8795975452591109} | 4.9849262 | 0.15191199 | 4.9783607 |
| {"model__colsample_bytree": 0.7468055921327309, "model__learning_rate": 0.04449931504202533, "model__max_depth": 4, "model__min_child_weight": 3, "model__subsample": 0.9598528437324805} | 4.9847731 | 0.1473817 | 4.9875903 |
| {"model__colsample_bytree": 0.8803345035229626, "model__learning_rate": 0.11350907222450568, "model__max_depth": 6, "model__min_child_weight": 2, "model__subsample": 0.9165996316800473} | 5.0975887 | 0.14269773 | 5.1443763 |
| {"model__colsample_bytree": 0.981565812704725, "model__learning_rate": 0.025097345730126792, "model__max_depth": 5, "model__min_child_weight": 5, "model__subsample": 0.8852444528883149} | 5.0803111 | 0.14563076 | 5.0538402 |
| {"model__colsample_bytree": 0.8834959481464842, "model__learning_rate": 0.025883288152464677, "model__max_depth": 2, "model__min_child_weight": 1, "model__subsample": 0.8574323980775167} | 6.2430148 | 0.20497535 | 6.121645 |
| {"model__colsample_bytree": 0.8199582915145766, "model__learning_rate": 0.03083320790170193, "model__max_depth": 5, "model__min_child_weight": 8, "model__subsample": 0.7698314021290912} | 5.0006207 | 0.14742757 | 4.9715781 |
| {"model__colsample_bytree": 0.7271819303598462, "model__learning_rate": 0.1022982511666359, "model__max_depth": 5, "model__min_child_weight": 7, "model__subsample": 0.9949692657420364} | 4.9953391 | 0.13578061 | 4.9545693 |
| {"model__colsample_bytree": 0.8400288679743939, "model__learning_rate": 0.13249255084204006, "model__max_depth": 6, "model__min_child_weight": 1, "model__subsample": 0.7195154778955838} | 5.1544306 | 0.14929088 | 5.1726871 |
| {"model__colsample_bytree": 0.9846656611759999, "model__learning_rate": 0.14570400413431991, "model__max_depth": 3, "model__min_child_weight": 2, "model__subsample": 0.7913841307520112} | 4.9507392 | 0.13981664 | 4.9258308 |
| {"model__colsample_bytree": 0.7293016342019151, "model__learning_rate": 0.11052912831401962, "model__max_depth": 5, "model__min_child_weight": 7, "model__subsample": 0.8829989973347863} | 4.9918578 | 0.13579625 | 4.9827857 |
| {"model__colsample_bytree": 0.9499584735208493, "model__learning_rate": 0.04667058168847151, "model__max_depth": 2, "model__min_child_weight": 4, "model__subsample": 0.7546708263364187} | 5.242338 | 0.17880727 | 5.168766 |
| {"model__colsample_bytree": 0.9266084230952957, "model__learning_rate": 0.07814448431140558, "model__max_depth": 3, "model__min_child_weight": 4, "model__subsample": 0.7554563366576581} | 4.9281662 | 0.15143719 | 4.9092684 |
| {"model__colsample_bytree": 0.9908753883293675, "model__learning_rate": 0.12189160292013931, "model__max_depth": 3, "model__min_child_weight": 2, "model__subsample": 0.9684482051282945} | 4.9367296 | 0.13269713 | 4.9185886 |
| {"model__colsample_bytree": 0.8793699936433255, "model__learning_rate": 0.1402342793778896, "model__max_depth": 5, "model__min_child_weight": 1, "model__subsample": 0.9883516073048046} | 5.0525062 | 0.12108273 | 5.0637603 |
| {"model__colsample_bytree": 0.9533601546034454, "model__learning_rate": 0.11841501376717262, "model__max_depth": 6, "model__min_child_weight": 8, "model__subsample": 0.8070259980080767} | 5.1257714 | 0.12587059 | 5.1208458 |
| {"model__colsample_bytree": 0.7842803529062142, "model__learning_rate": 0.09283701039478107, "model__max_depth": 2, "model__min_child_weight": 5, "model__subsample": 0.9406590942262119} | 4.9219546 | 0.16145909 | 4.9136696 |
| {"model__colsample_bytree": 0.7223651931039312, "model__learning_rate": 0.14836086707506466, "model__max_depth": 2, "model__min_child_weight": 4, "model__subsample": 0.7880464524154114} | 4.9120529 | 0.126665 | 4.9059925 |
| {"model__colsample_bytree": 0.7042239468145253, "model__learning_rate": 0.049855300511100646, "model__max_depth": 4, "model__min_child_weight": 3, "model__subsample": 0.9313811040057837} | 4.9654734 | 0.14674914 | 4.9650908 |
| {"model__colsample_bytree": 0.722213395520227, "model__learning_rate": 0.06980821606803408, "model__max_depth": 2, "model__min_child_weight": 4, "model__subsample": 0.958931027762678} | 4.9990748 | 0.15157738 | 4.98734 |
| {"model__colsample_bytree": 0.8869894380482674, "model__learning_rate": 0.06636225310658114, "model__max_depth": 6, "model__min_child_weight": 3, "model__subsample": 0.8773893363123181} | 5.0227608 | 0.12887993 | 5.0215979 |

### Candidate selection

| Model | Validation RMSE |
| --- | --- |
| Linear regression | 4.7894745 |
| KNN | 6.8779902 |
| Ridge | 4.7886828 |
| Lasso | 4.7838712 |
| ElasticNet | 4.7832571 |
| Random forest | 5.311092 |
| XGBoost | 4.9059925 |
| XGBoost early stopping | 4.9064627 |

Selected model: ElasticNet.

Experiment data version: `243f86b5baad4ccab41afab96bfb682413cedcd3d7280077672829f4a610c0c6`.

The experiment register contains exactly one FINAL row with test metrics. Baseline and forest reporting figures do not participate in selection.

## 7. Held-out performance

| Metric | Value |
| --- | --- |
| Baseline RMSE | 14.749624 |
| Final RMSE | 4.9200687 |
| Final MAE | 3.5367031 |
| Final R-squared | 0.88872076 |
| RMSE reduction, percent | 66.642752 |
| 30 percent criterion | Met |
| Residual mean | -0.041033781 |
| Residual standard deviation | 4.9209264 |

The mean absolute estimation error is 3.54 minutes.

### City segments

| City | Orders | RMSE | Residual SD |
| --- | --- | --- | --- |
| Bengaluru | 518 | 4.6281017 | 4.6324094 |
| Delhi | 450 | 4.7400123 | 4.7431061 |
| Hyderabad | 426 | 4.9341643 | 4.9393895 |
| Mumbai | 525 | 4.8215236 | 4.8260912 |
| Pune | 473 | 5.4639962 | 5.4592806 |

### Distance segments

Short: at most 3 km; medium: above 3 and at most 7 km; long: above 7 km. Missing distance is a separate segment.

| Distance | Orders | RMSE | Residual SD |
| --- | --- | --- | --- |
| short | 950 | 3.6010356 | 3.6029321 |
| medium | 1021 | 4.2023436 | 4.197241 |
| long | 330 | 5.5819285 | 5.5861923 |
| distance missing | 91 | 13.776705 | 13.825171 |

Residual spread increases across the three observed distance bands. Wider ETA intervals should be considered for longer deliveries.

The least reliable distance segment is distance missing, with RMSE 13.78 minutes.

The dataset is synthetic; operational reliability on real orders has not been established.

Repeated tuning against the same training validation partition can produce optimistic validation estimates.

## 8. Model artifact

File: `eta_pipeline.joblib`.

SHA-256: `b06e45f7dcb8ad326e7c60aed746d63752c26abdb6c00d38fe31591bd591caee`.

Size: 3,486 bytes.

Reloaded predictions agree for five test orders. Never load a joblib artifact from an untrusted source.
