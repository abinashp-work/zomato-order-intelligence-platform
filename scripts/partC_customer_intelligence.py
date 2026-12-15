"""Generate the customer-intelligence assessment report."""

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

from src.customer_intelligence import (
    detect_anomalies,
    segment_customers,
)
from src.modelling import (
    DATA,
    SEED,
    digest,
    frame_table,
    load_partitions,
    table,
    write_report,
)
from src.recommender import (
    ITEM_COUNT,
    USER_COUNT,
    fit_recommender,
)

REPORT = "partC_customer_intelligence.md"

ANOMALY_METRICS = [
    "flagged",
    "true_positives",
    "precision",
    "recall",
    "f1",
]

SOURCE_FILES = (
    "customers.csv",
    "restaurants.csv",
    "anomaly_truth.csv",
    "interactions.csv",
    "train.csv",
    "test.csv",
)


def evaluate_recommender(interactions: pd.DataFrame):
    train, test = train_test_split(
        interactions,
        test_size=0.2,
        random_state=SEED,
    )

    fit = fit_recommender(train)

    held_out_users = (
        test["user_id"].to_numpy(dtype=int) - 1
    )

    held_out_items = (
        test["restaurant_id"].to_numpy(dtype=int) - 1
    )

    assert not fit.known[
        held_out_users, held_out_items
    ].any(), "Held-out ratings present in fitted matrix"

    actual = test["rating"].to_numpy(dtype=float)

    baseline = np.full(
        len(test),
        fit.global_mean,
    )

    predictions = np.asarray([
        fit.predict(user, restaurant)
        for user, restaurant in zip(
            test["user_id"],
            test["restaurant_id"],
        )
    ])

    assert np.isfinite(predictions).all()

    baseline_rmse = float(
        root_mean_squared_error(actual, baseline)
    )

    item_rmse = float(
        root_mean_squared_error(actual, predictions)
    )

    sparsity = 1 - (
        len(interactions) / (USER_COUNT * ITEM_COUNT)
    )

    training_sparsity = 1 - (
        len(train) / (USER_COUNT * ITEM_COUNT)
    )

    full_fit = fit_recommender(interactions)

    recommendation_rows = []
    known_counts = []

    for user in (1, 2, 3):
        recommendations = full_fit.recommend(user, k=5)

        already_rated = set(
            interactions.loc[
                interactions["user_id"].eq(user),
                "restaurant_id",
            ]
        )

        known_counts.append((user, len(already_rated)))

        assert len(recommendations) == 5
        assert len({row[0] for row in recommendations}) == 5

        assert not already_rated.intersection(
            item for item, _ in recommendations
        )

        assert recommendations == sorted(
            recommendations,
            key=lambda row: (-row[1], row[0]),
        )

        for rank, (item, score) in enumerate(
            recommendations, start=1
        ):
            recommendation_rows.append((
                user,
                rank,
                item,
                f"{score:.6f}",
            ))

    assert len(recommendation_rows) == 15

    return {
        "train_ratings": len(train),
        "test_ratings": len(test),
        "total_ratings": len(interactions),
        "sparsity": sparsity,
        "training_sparsity": training_sparsity,
        "baseline_rmse": baseline_rmse,
        "item_rmse": item_rmse,
        "relative_improvement": 1 - item_rmse / baseline_rmse,
        "recommendations": recommendation_rows,
        "known_counts": known_counts,
    }


def anomaly_recommendation(anomalies, order_value_skew):
    best = anomalies["preferred"]

    z_score = anomalies["methods"].loc[
        anomalies["methods"]["method"].eq("Z-score")
    ].iloc[0]

    heavy_skew = abs(order_value_skew) > 1

    skew_statement = (
        "Strong skew is present."
        if heavy_skew else
        "Strong skew is not indicated by the measured coefficient."
    )

    recommendation = (
        f"Deploy {best['method']} for a controlled pilot: "
        f"it achieves F1={best['f1']:.4f}, precision="
        f"{best['precision']:.4f} and recall="
        f"{best['recall']:.4f}, using maximum F1 as the "
        "selection criterion. "
        "A z-score rule can fail under skew and masking "
        "because extreme values shift the mean and inflate "
        "the standard deviation. "
        f"Part A basket-value skewness is {order_value_skew:.4f}. "
        f"{skew_statement} "
        f"Z-score F1 is {z_score['f1']:.4f}. "
        "Injected high-value baskets influence the distribution; "
        "the reported results show how effective the rule remains "
        "despite that risk. "
        "Flagged orders should receive human review rather "
        "than automatic rejection."
    )

    assert len(recommendation.split()) <= 120

    return recommendation


def main():
    manifest = {
        name: digest(DATA / name)
        for name in SOURCE_FILES
    }

    customers = pd.read_csv(DATA / "customers.csv")
    restaurants = pd.read_csv(DATA / "restaurants.csv")
    truth = pd.read_csv(DATA / "anomaly_truth.csv")
    interactions = pd.read_csv(DATA / "interactions.csv")

    assert len(customers) == 1800
    assert customers["customer_id"].is_unique

    assert len(restaurants) == 240
    assert restaurants["restaurant_id"].is_unique

    assert len(truth) == 120
    assert truth["order_id"].is_unique

    assert len(interactions) == 19694

    assert interactions["restaurant_id"].isin(
        restaurants["restaurant_id"]
    ).all()

    segmentation = segment_customers(customers)

    train, test = load_partitions()

    cleaned = pd.concat(
        [train, test],
        ignore_index=True,
    ).sort_values(
        "order_id",
        kind="stable",
    ).reset_index(drop=True)

    assert len(cleaned) == 11960
    assert cleaned["order_id"].is_unique

    anomalies = detect_anomalies(
        cleaned,
        set(truth["order_id"]),
    )

    order_value_skew = float(skew(
        train["order_value_inr"].to_numpy(dtype=float),
        bias=False,
    ))

    deployment = anomaly_recommendation(
        anomalies,
        order_value_skew,
    )

    recommender = evaluate_recommender(interactions)

    catalogue = restaurants.set_index("restaurant_id")

    recommendations = [
        (
            user,
            rank,
            item,
            catalogue.loc[item, "cuisine"],
            predicted_rating,
        )
        for user, rank, item, predicted_rating
        in recommender["recommendations"]
    ]

    selected_k = segmentation["selected_k"]

    chosen = segmentation["selection"].loc[
        segmentation["selection"]["k"].eq(selected_k)
    ].iloc[0]

    baseline_rmse = recommender["baseline_rmse"]
    item_rmse = recommender["item_rmse"]

    baseline_comparison = (
        "The item-based predictor has lower held-out RMSE."
        if item_rmse < baseline_rmse
        else
        "The item-based predictor does not improve on the baseline."
    )

    sections = [
        "# Part C — Customer intelligence",
        "## 1. Customer segmentation",
        (
            "The four behavioural variables are standardised "
            "using zero-mean, unit-variance scaling. Customer "
            "identifiers and cities are not clustering inputs. "
            "K-means uses ten initialisations per candidate "
            "and seed 42."
        ),
        (
            "WCSS measures the sum of squared distances from "
            "observations to their assigned cluster centroid. "
            "The Dunn index uses the smallest Euclidean distance "
            "between points assigned to different clusters divided "
            "by the largest distance between any two points in "
            "the same cluster. It is computed directly from the "
            "pairwise distance matrix."
        ),
        frame_table(segmentation["selection"]),
        (
            "The WCSS elbow is estimated using the maximum "
            "perpendicular distance from the normalised inertia "
            "curve to the line connecting its endpoints."
        ),
        f"WCSS elbow: K={segmentation['elbow_k']}.",
        f"Maximum Dunn index: K={segmentation['max_dunn_k']}.",
        segmentation["rationale"],
        (
            f"Selected K: {selected_k}; "
            f"WCSS={chosen['wcss']:.6f}; "
            f"Dunn={chosen['dunn']:.6f}."
        ),
        "## 2. Segment profiles and dimensionality reduction",
        (
            "Profiles use original customer units. Promotion "
            "share and late-night share are fractions between "
            "zero and one. Names describe measured behaviour, "
            "not inferred personal or demographic attributes."
        ),
        frame_table(segmentation["profiles"]),
        (
            "The recommended actions are campaign hypotheses. "
            "Their incremental impact and cost should be "
            "evaluated through controlled experiments."
        ),
        "### PCA explained variance",
        frame_table(segmentation["pca_variance"]),
        (
            "Sum of explained-variance ratios: "
            f"{segmentation['pca_variance']['explained_variance_ratio'].sum():.10f}."
        ),
        (
            "Components required to retain at least 95 percent "
            f"of variance: {segmentation['components_95']}."
        ),
        "### Two-dimensional centroid coordinates",
        frame_table(segmentation["pca_centres"]),
        (
            "PCA preserves directions of linear variance rather "
            "than necessarily preserving the separation most useful "
            "for customer segmentation. A two-dimensional "
            "projection can conceal variation in promotion and "
            "ordering behaviour captured by later components."
        ),
        "## 3. Basket anomaly detection",
        (
            "The unsupervised anomaly analysis uses all 11,960 "
            "cleaned orders, combining the Part A training and "
            "test partitions as prescribed. Numeric medians are "
            "estimated on this combined population for Part C "
            "only; they are not written back to Part A or used "
            "by either supervised prediction pipeline."
        ),
        (
            "Isolation Forest uses items, order_value_inr, "
            "distance_km, prep_time_min and rider_load. "
            "Order identifiers and anomaly labels are excluded "
            "from every detector input."
        ),
        "### Evaluation population",
        table(
            ("Measure", "Value"),
            [
                ("Cleaned orders", len(cleaned)),
                ("Original injected anomalies", len(truth)),
                (
                    "Eligible injected anomalies",
                    anomalies["eligible_anomalies"],
                ),
                (
                    "Truth IDs removed during cleaning",
                    len(anomalies["excluded_truth_ids"]),
                ),
            ],
        ),
        (
            "Recall uses the injected anomaly IDs present in "
            "the cleaned evaluation population. Orders removed "
            "during mandatory cleaning cannot be scored."
        ),
        "Excluded truth IDs: "
        + (
            ", ".join(map(str, anomalies["excluded_truth_ids"]))
            or "None"
        ),
        "### Combined-population imputation values",
        table(
            ("Feature", "Median"),
            anomalies["medians"].items(),
        ),
        "### Univariate thresholds",
        table(
            ("Parameter", "Value"),
            [
                ("Basket-value mean", anomalies["mean"]),
                (
                    "Population standard deviation",
                    anomalies["standard_deviation"],
                ),
                ("Absolute z-score threshold", 3),
                ("Lower IQR fence", anomalies["lower_fence"]),
                ("Upper IQR fence", anomalies["upper_fence"]),
            ],
        ),
        frame_table(
            anomalies["methods"][
                ["method", *ANOMALY_METRICS]
            ]
        ),
        "### Error-count reconciliation",
        frame_table(
            anomalies["methods"][
                ["method", "false_positives", "false_negatives"]
            ]
        ),
        "## 4. Sensitivity analysis and deployment decision",
        frame_table(
            anomalies["sensitivity"][
                ["contamination", *ANOMALY_METRICS]
            ]
        ),
        deployment,
        (
            "The supplied anomaly truth was used to compare "
            "detectors and contamination settings. These figures "
            "are retrospective benchmark results, not a separate "
            "prospective estimate of performance after choosing "
            "the preferred detector."
        ),
        "## 5. Item-based collaborative filtering",
        table(
            ("Matrix characteristic", "Value"),
            [
                ("User domain", USER_COUNT),
                ("Restaurant domain", ITEM_COUNT),
                ("Possible ratings", USER_COUNT * ITEM_COUNT),
                ("Observed ratings", len(interactions)),
                ("Full matrix sparsity", recommender["sparsity"]),
                (
                    "Training matrix sparsity",
                    recommender["training_sparsity"],
                ),
                ("Training ratings", recommender["train_ratings"]),
                ("Held-out ratings", recommender["test_ratings"]),
            ],
        ),
        (
            "The rating panel is independent of customers.csv. "
            "The full 3,000 by 80 matrix includes panel users "
            "without observed ratings."
        ),
        "### Prediction method",
        (
            "Twenty percent of rating records are held out "
            "using seed 42. User means and restaurant "
            "similarities are fitted on training ratings only."
        ),
        (
            "Each observed rating is centred by subtracting "
            "its user's training mean. Unrated entries are "
            "represented by zero in the centred matrix. "
            "Cosine similarity is computed between its "
            "restaurant columns."
        ),
        (
            "For a candidate restaurant, retain at most ten "
            "restaurants previously rated by the user with "
            "strictly positive similarity. Sort by descending "
            "similarity, breaking ties by ascending restaurant ID."
        ),
        (
            "The predicted rating is the user's mean plus the "
            "similarity-weighted sum of centred neighbour ratings "
            "divided by the sum of absolute neighbour similarities."
        ),
        (
            "When no positive neighbour exists, use the user's "
            "training mean. Users without training ratings receive "
            "the global training mean. Predictions are not clipped "
            "or rounded when computing RMSE."
        ),
        "### Held-out rating evaluation",
        table(
            ("Predictor", "RMSE"),
            [
                ("Global training mean", baseline_rmse),
                ("Item-based collaborative filtering", item_rmse),
            ],
        ),
        baseline_comparison,
        (
            f"Relative RMSE improvement: "
            f"{recommender['relative_improvement']:.4%}."
        ),
        (
            f"Only {1 - recommender['sparsity']:.2%} of the full "
            "user-restaurant matrix contains observed ratings. "
            "Mean-centring and positive-neighbour aggregation "
            "can recover shared preferences, but sparse overlap "
            "makes individual similarity estimates unstable "
            "and can force fallback predictions."
        ),
        "### Top-five restaurant recommendations",
        (
            "The recommendation model is refitted on all observed "
            "ratings after held-out evaluation. All restaurants "
            "previously rated by each user are excluded, including "
            "those held out during evaluation."
        ),
        table(
            ("User", "Known ratings in full panel"),
            recommender["known_counts"],
        ),
        table(
            (
                "User", "Rank", "Restaurant ID",
                "Cuisine", "Predicted rating",
            ),
            recommendations,
        ),
        (
            "Final ranking uses predicted ratings rounded to "
            "six decimals in descending order. Equal rounded "
            "scores are ordered by ascending restaurant ID. "
            "Each list contains five distinct, previously "
            "unrated restaurants."
        ),
        "## 6. Reproduction and limitations",
        "    PYTHONPATH=. python scripts/partC_customer_intelligence.py",
        table(
            ("Input artifact", "SHA-256"),
            manifest.items(),
        ),
        (
            "The customer profiles, injected anomalies and "
            "ratings are synthetic. The results do not establish "
            "marketing effectiveness, fraud-detection reliability "
            "or recommendation quality on real users."
        ),
    ]

    assert {
        name: digest(DATA / name)
        for name in SOURCE_FILES
    } == manifest

    write_report(REPORT, sections)

    print("Part C: customer intelligence")

    print("\nSegmentation")
    print(segmentation["selection"].to_string(index=False))
    print(f"Selected K: {selected_k}")
    print(f"WCSS elbow K: {segmentation['elbow_k']}")
    print(f"Maximum Dunn K: {segmentation['max_dunn_k']}")
    print(segmentation["profiles"].to_string(index=False))

    print("\nPCA")
    print(segmentation["pca_variance"].to_string(index=False))
    print(segmentation["pca_centres"].to_string(index=False))
    print(f"Components for 95% variance: {segmentation['components_95']}")

    print("\nAnomaly detection")
    print(f"Eligible anomaly truth: {anomalies['eligible_anomalies']}")
    print(f"Excluded truth IDs: {anomalies['excluded_truth_ids']}")
    print(anomalies["methods"].to_string(index=False))
    print(anomalies["sensitivity"].to_string(index=False))
    print(f"Preferred anomaly detector: {anomalies['preferred']['method']}")
    print(f"Part A basket-value skewness: {order_value_skew:.8f}")

    print("\nRecommendation evaluation")
    print(f"Full matrix sparsity: {recommender['sparsity']:.6%}")
    print(f"Training ratings: {recommender['train_ratings']}")
    print(f"Held-out ratings: {recommender['test_ratings']}")
    print(f"Global-mean RMSE: {baseline_rmse:.8f}")
    print(f"Item-based RMSE: {item_rmse:.8f}")
    print(f"Relative RMSE improvement: {recommender['relative_improvement']:.6%}")

    for user in (1, 2, 3):
        rows = [
            (item, predicted_rating)
            for uid, _, item, _, predicted_rating
            in recommendations
            if uid == user
        ]
        print(f"User {user} recommendations: {rows}")

    assert item_rmse < baseline_rmse, (
        "Item-based predictor failed to improve on the baseline"
    )

    print("Previously rated restaurants excluded: passed")
    print("Recommendation ordering and tie-breaks: passed")
    print("Original input checksums preserved")
    print(f"Report: reports/{REPORT}")
    print("Part C acceptance assertions passed")


if __name__ == "__main__":
    main()
