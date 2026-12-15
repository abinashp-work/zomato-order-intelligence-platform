# Part C — Customer intelligence

## 1. Customer segmentation

The four behavioural variables are standardised using zero-mean, unit-variance scaling. Customer identifiers and cities are not clustering inputs. K-means uses ten initialisations per candidate and seed 42.

WCSS measures the sum of squared distances from observations to their assigned cluster centroid. The Dunn index uses the smallest Euclidean distance between points assigned to different clusters divided by the largest distance between any two points in the same cluster. It is computed directly from the pairwise distance matrix.

| k | wcss | dunn |
| --- | --- | --- |
| 2 | 3587.0425 | 0.17404772 |
| 3 | 900.64265 | 0.33418249 |
| 4 | 811.7905 | 0.01084212 |
| 5 | 741.75133 | 0.01376965 |
| 6 | 702.14866 | 0.028165402 |
| 7 | 667.21308 | 0.028165402 |

The WCSS elbow is estimated using the maximum perpendicular distance from the normalised inertia curve to the line connecting its endpoints.

WCSS elbow: K=3.

Maximum Dunn index: K=3.

K=3 is both the geometric WCSS elbow and the maximum-Dunn solution. Both criteria therefore support the same segmentation.

Selected K: 3; WCSS=900.642647; Dunn=0.334182.

## 2. Segment profiles and dimensionality reduction

Profiles use original customer units. Promotion share and late-night share are fractions between zero and one. Names describe measured behaviour, not inferred personal or demographic attributes.

| segment | customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share | business_name | recommended_action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 338 | 5.0759763 | 647.26793 | 0.15011834 | 0.40159763 | Premium late-night customers (S0) | Schedule premium restaurant availability and targeted late-night delivery offers. |
| 1 | 842 | 3.0630404 | 280.61848 | 0.10084323 | 0.054453682 | Occasional value-conscious customers (S1) | Test low-minimum-order bundles and measured reactivation campaigns. |
| 2 | 620 | 9.0078871 | 421.31381 | 0.45079032 | 0.097419355 | Frequent promotion-responsive customers (S2) | Test frequency-based loyalty incentives with a controlled promotion budget. |

The recommended actions are campaign hypotheses. Their incremental impact and cost should be evaluated through controlled experiments.

### PCA explained variance

| component | explained_variance_ratio | cumulative_variance_ratio |
| --- | --- | --- |
| 1 | 0.53410529 | 0.53410529 |
| 2 | 0.4045735 | 0.93867879 |
| 3 | 0.033699143 | 0.97237793 |
| 4 | 0.027622068 | 1 |

Sum of explained-variance ratios: 1.0000000000.

Components required to retain at least 95 percent of variance: 3.

### Two-dimensional centroid coordinates

| segment | PC1 | PC2 |
| --- | --- | --- |
| 0 | 1.4339599 | 2.2304628 |
| 1 | -1.5105781 | 0.039807225 |
| 2 | 1.2697231 | -1.2700227 |

PCA preserves directions of linear variance rather than necessarily preserving the separation most useful for customer segmentation. A two-dimensional projection can conceal variation in promotion and ordering behaviour captured by later components.

## 3. Basket anomaly detection

The unsupervised anomaly analysis uses all 11,960 cleaned orders, combining the Part A training and test partitions as prescribed. Numeric medians are estimated on this combined population for Part C only; they are not written back to Part A or used by either supervised prediction pipeline.

Isolation Forest uses items, order_value_inr, distance_km, prep_time_min and rider_load. Order identifiers and anomaly labels are excluded from every detector input.

### Evaluation population

| Measure | Value |
| --- | --- |
| Cleaned orders | 11960 |
| Original injected anomalies | 120 |
| Eligible injected anomalies | 120 |
| Truth IDs removed during cleaning | 0 |

Recall uses the injected anomaly IDs present in the cleaned evaluation population. Orders removed during mandatory cleaning cannot be scored.

Excluded truth IDs: None

### Combined-population imputation values

| Feature | Median |
| --- | --- |
| items | 4 |
| order_value_inr | 710 |
| distance_km | 3.55 |
| prep_time_min | 18.2 |
| rider_load | 2 |

### Univariate thresholds

| Parameter | Value |
| --- | --- |
| Basket-value mean | 1019.2278 |
| Population standard deviation | 2721.3713 |
| Absolute z-score threshold | 3 |
| Lower IQR fence | -583.5 |
| Upper IQR fence | 2052.5 |

| method | flagged | true_positives | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- |
| Z-score | 120 | 120 | 1 | 1 | 1 |
| IQR | 156 | 120 | 0.76923077 | 1 | 0.86956522 |
| Isolation Forest (0.01) | 120 | 119 | 0.99166667 | 0.99166667 | 0.99166667 |

### Error-count reconciliation

| method | false_positives | false_negatives |
| --- | --- | --- |
| Z-score | 0 | 0 |
| IQR | 36 | 0 |
| Isolation Forest (0.01) | 1 | 1 |

## 4. Sensitivity analysis and deployment decision

| contamination | flagged | true_positives | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 1 | 0.5 | 0.66666667 |
| 0.01 | 120 | 119 | 0.99166667 | 0.99166667 | 0.99166667 |
| 0.02 | 240 | 120 | 0.5 | 1 | 0.66666667 |

Deploy Z-score for a controlled pilot: it achieves F1=1.0000, precision=1.0000 and recall=1.0000, using maximum F1 as the selection criterion. A z-score rule can fail under skew and masking because extreme values shift the mean and inflate the standard deviation. Part A basket-value skewness is 10.5778. Strong skew is present. Z-score F1 is 1.0000. Injected high-value baskets influence the distribution; the reported results show how effective the rule remains despite that risk. Flagged orders should receive human review rather than automatic rejection.

The supplied anomaly truth was used to compare detectors and contamination settings. These figures are retrospective benchmark results, not a separate prospective estimate of performance after choosing the preferred detector.

## 5. Item-based collaborative filtering

| Matrix characteristic | Value |
| --- | --- |
| User domain | 3000 |
| Restaurant domain | 80 |
| Possible ratings | 240000 |
| Observed ratings | 19694 |
| Full matrix sparsity | 0.91794167 |
| Training matrix sparsity | 0.93435417 |
| Training ratings | 15755 |
| Held-out ratings | 3939 |

The rating panel is independent of customers.csv. The full 3,000 by 80 matrix includes panel users without observed ratings.

### Prediction method

Twenty percent of rating records are held out using seed 42. User means and restaurant similarities are fitted on training ratings only.

Each observed rating is centred by subtracting its user's training mean. Unrated entries are represented by zero in the centred matrix. Cosine similarity is computed between its restaurant columns.

For a candidate restaurant, retain at most ten restaurants previously rated by the user with strictly positive similarity. Sort by descending similarity, breaking ties by ascending restaurant ID.

The predicted rating is the user's mean plus the similarity-weighted sum of centred neighbour ratings divided by the sum of absolute neighbour similarities.

When no positive neighbour exists, use the user's training mean. Users without training ratings receive the global training mean. Predictions are not clipped or rounded when computing RMSE.

### Held-out rating evaluation

| Predictor | RMSE |
| --- | --- |
| Global training mean | 1.1751048 |
| Item-based collaborative filtering | 1.0054502 |

The item-based predictor has lower held-out RMSE.

Relative RMSE improvement: 14.4374%.

Only 8.21% of the full user-restaurant matrix contains observed ratings. Mean-centring and positive-neighbour aggregation can recover shared preferences, but sparse overlap makes individual similarity estimates unstable and can force fallback predictions.

### Top-five restaurant recommendations

The recommendation model is refitted on all observed ratings after held-out evaluation. All restaurants previously rated by each user are excluded, including those held out during evaluation.

| User | Known ratings in full panel |
| --- | --- |
| 1 | 7 |
| 2 | 6 |
| 3 | 3 |

| User | Rank | Restaurant ID | Cuisine | Predicted rating |
| --- | --- | --- | --- | --- |
| 1 | 1 | 71 | Chinese | 2.469076 |
| 1 | 2 | 58 | Chinese | 2.343936 |
| 1 | 3 | 56 | Biryani | 2.288605 |
| 1 | 4 | 46 | Biryani | 2.282392 |
| 1 | 5 | 6 | Chinese | 2.278685 |
| 2 | 1 | 42 | Biryani | 4.781524 |
| 2 | 2 | 68 | Biryani | 4.723649 |
| 2 | 3 | 10 | Chinese | 4.698831 |
| 2 | 4 | 8 | Chinese | 4.680101 |
| 2 | 5 | 59 | Biryani | 4.644614 |
| 3 | 1 | 1 | Desserts | 4.000000 |
| 3 | 2 | 11 | Pizza | 4.000000 |
| 3 | 3 | 12 | Pizza | 4.000000 |
| 3 | 4 | 13 | Pizza | 4.000000 |
| 3 | 5 | 14 | Desserts | 4.000000 |

Final ranking uses predicted ratings rounded to six decimals in descending order. Equal rounded scores are ordered by ascending restaurant ID. Each list contains five distinct, previously unrated restaurants.

## 6. Reproduction and limitations

    PYTHONPATH=. python scripts/partC_customer_intelligence.py

| Input artifact | SHA-256 |
| --- | --- |
| customers.csv | 5f9a38f4e2584e21538d8d0b9315e526955c69d899156caf60942144378b50c5 |
| restaurants.csv | f72e23b27c5521a982e62f865a46e6a28c41c2af04d6e39a4904aa2c5b8c2631 |
| anomaly_truth.csv | f6220ade8d790b1d7df650a6a2c304a16a567a570eb108e47c6e7ff515b2de9f |
| interactions.csv | 277a9c3b28dece7640d45f5e8243b4ad4b805709c49d9bf84e0f6a689e222fd5 |
| train.csv | 243f86b5baad4ccab41afab96bfb682413cedcd3d7280077672829f4a610c0c6 |
| test.csv | 25dd0a7743c880e05c17514d5c68d913a5e9e05014f041025f43464ac807ca2f |

The customer profiles, injected anomalies and ratings are synthetic. The results do not establish marketing effectiveness, fraud-detection reliability or recommendation quality on real users.
