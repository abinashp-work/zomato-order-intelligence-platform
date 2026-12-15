"""Customer segmentation and basket anomaly detection."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

SEED = 42

CUSTOMER_FEATURES = (
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
)

ANOMALY_FEATURES = (
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
)


def dunn_index(
    distances: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Minimum inter-cluster separation divided by maximum diameter."""

    labels = np.asarray(labels)

    if distances.shape != (len(labels), len(labels)):
        raise ValueError("Distance matrix and labels are inconsistent")

    if len(np.unique(labels)) < 2:
        raise ValueError("Dunn index requires at least two clusters")

    same_cluster = labels[:, None] == labels[None, :]

    separation = float(distances[~same_cluster].min())
    diameter = float(distances[same_cluster].max())

    if diameter <= 0:
        raise ValueError("Maximum cluster diameter must be positive")

    return separation / diameter


def select_cluster_count(results: pd.DataFrame):
    """Combine the normalised WCSS elbow with cluster separation."""

    k = results["k"].to_numpy(dtype=float)
    wcss = results["wcss"].to_numpy(dtype=float)

    if len(k) < 3 or np.ptp(wcss) <= 0:
        raise ValueError("Insufficient inertia variation")

    x = (k - k.min()) / np.ptp(k)
    y = (wcss - wcss.min()) / np.ptp(wcss)

    elbow_distance = (1 - x - y) / np.sqrt(2)

    elbow_index = int(np.argmax(elbow_distance))
    dunn_index_position = int(
        np.argmax(results["dunn"].to_numpy())
    )

    elbow_k = int(k[elbow_index])
    dunn_k = int(k[dunn_index_position])

    if elbow_k == dunn_k:
        selected = elbow_k
        rationale = (
            f"K={selected} is both the geometric WCSS elbow "
            "and the maximum-Dunn solution. Both criteria "
            "therefore support the same segmentation."
        )
    else:
        selected = dunn_k
        rationale = (
            f"The WCSS elbow occurs at K={elbow_k}, while "
            f"the Dunn index is highest at K={dunn_k}. "
            f"K={selected} is retained because inter-cluster "
            "separation relative to cluster diameter is the "
            "primary quality criterion when the two disagree."
        )

    return selected, elbow_k, dunn_k, rationale


def segment_customers(customers: pd.DataFrame) -> dict:
    values = customers.loc[:, list(CUSTOMER_FEATURES)]

    if values.isna().any().any():
        raise ValueError("Missing behavioural customer attributes")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(values)

    distances = cdist(scaled, scaled, metric="euclidean")

    models = {}
    records = []

    for k in range(2, 8):
        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=SEED,
        ).fit(scaled)

        models[k] = model

        records.append({
            "k": k,
            "wcss": float(model.inertia_),
            "dunn": dunn_index(distances, model.labels_),
        })

    results = pd.DataFrame(records)

    assert results["wcss"].diff().dropna().le(1e-8).all()

    selected, elbow, best_dunn, rationale = select_cluster_count(
        results
    )

    model = models[selected]

    assignments = customers.copy()
    assignments["segment"] = model.labels_

    profiles = (
        assignments.groupby("segment", sort=True)
        .agg(
            customers=("customer_id", "size"),
            monthly_orders=("monthly_orders", "mean"),
            avg_order_value_inr=("avg_order_value_inr", "mean"),
            promo_share=("promo_share", "mean"),
            late_night_share=("late_night_share", "mean"),
        )
        .reset_index()
    )

    segment_names = []
    actions = []

    for segment in profiles["segment"]:
        centre = model.cluster_centers_[segment]

        if centre[3] > 0.75 and centre[1] > 0.5:
            name = "Premium late-night customers"
            action = (
                "Schedule premium restaurant availability "
                "and targeted late-night delivery offers."
            )
        elif centre[0] > 0.5 and centre[2] > 0.5:
            name = "Frequent promotion-responsive customers"
            action = (
                "Test frequency-based loyalty incentives "
                "with a controlled promotion budget."
            )
        elif centre[0] < 0 and centre[1] < 0:
            name = "Occasional value-conscious customers"
            action = (
                "Test low-minimum-order bundles and "
                "measured reactivation campaigns."
            )
        elif centre[1] >= centre[0]:
            name = "Higher-value customers"
            action = (
                "Test restaurant bundles and basket-based "
                "loyalty rewards."
            )
        else:
            name = "Regular customers"
            action = (
                "Test repeat-order incentives and "
                "favourite-restaurant reminders."
            )

        segment_names.append(f"{name} (S{segment})")
        actions.append(action)

    profiles["business_name"] = segment_names
    profiles["recommended_action"] = actions

    assert profiles["customers"].sum() == len(customers)
    assert len(profiles) == selected

    pca = PCA(n_components=4, svd_solver="full")
    pca.fit(scaled)

    variance = pca.explained_variance_ratio_
    cumulative = np.cumsum(variance)

    np.testing.assert_allclose(
        variance.sum(), 1.0, atol=1e-6, rtol=0
    )

    retained = int(
        np.searchsorted(cumulative, 0.95) + 1
    )

    coordinates = pca.transform(
        model.cluster_centers_
    )[:, :2]

    pca_centres = pd.DataFrame({
        "segment": np.arange(selected),
        "PC1": coordinates[:, 0],
        "PC2": coordinates[:, 1],
    })

    pca_variance = pd.DataFrame({
        "component": np.arange(1, 5),
        "explained_variance_ratio": variance,
        "cumulative_variance_ratio": cumulative,
    })

    return {
        "selection": results,
        "selected_k": selected,
        "elbow_k": elbow,
        "max_dunn_k": best_dunn,
        "rationale": rationale,
        "profiles": profiles,
        "pca_variance": pca_variance,
        "pca_centres": pca_centres,
        "components_95": retained,
    }


def anomaly_metrics(
    truth: np.ndarray,
    flagged: np.ndarray,
) -> dict:
    truth = np.asarray(truth, dtype=bool)
    flagged = np.asarray(flagged, dtype=bool)

    if truth.ndim != 1 or truth.shape != flagged.shape:
        raise ValueError("Anomaly labels must have matching shapes")

    tp = int(np.count_nonzero(truth & flagged))
    fp = int(np.count_nonzero(~truth & flagged))
    fn = int(np.count_nonzero(truth & ~flagged))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "flagged": int(flagged.sum()),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def detect_anomalies(
    orders: pd.DataFrame,
    truth_ids: set,
) -> dict:
    if not orders["order_id"].is_unique:
        raise ValueError("Duplicate order identifiers")

    matrix = orders.loc[
        :, list(ANOMALY_FEATURES)
    ].astype(float)

    medians = matrix.median()
    matrix = matrix.fillna(medians)

    assert np.isfinite(matrix.to_numpy()).all()

    eligible_ids = set(orders["order_id"])

    truth = (
        orders["order_id"].isin(truth_ids)
        .to_numpy(dtype=bool)
    )

    assert truth.any()

    values = matrix["order_value_inr"]

    mean = float(values.mean())
    standard_deviation = float(values.std(ddof=0))

    if standard_deviation <= 0:
        raise ValueError("Undefined basket-value z-score")

    z_scores = (
        (values.to_numpy() - mean) / standard_deviation
    )

    z_flags = np.abs(z_scores) > 3

    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1

    lower = float(q1 - 1.5 * iqr)
    upper = float(q3 + 1.5 * iqr)

    iqr_flags = (
        values.lt(lower) | values.gt(upper)
    ).to_numpy()

    sensitivity = []

    for contamination in (0.005, 0.01, 0.02):
        estimator = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=SEED,
            n_jobs=2,
        )

        prediction = estimator.fit_predict(matrix)

        result = anomaly_metrics(
            truth, prediction == -1
        )

        sensitivity.append({
            "contamination": contamination,
            **result,
        })

    methods = [
        {
            "method": "Z-score",
            **anomaly_metrics(truth, z_flags),
        },
        {
            "method": "IQR",
            **anomaly_metrics(truth, iqr_flags),
        },
        {
            "method": "Isolation Forest (0.01)",
            **{
                key: value
                for key, value in sensitivity[1].items()
                if key != "contamination"
            },
        },
    ]

    candidates = methods[:2] + [
        {
            "method": (
                f"Isolation Forest ({row['contamination']})"
            ),
            **{
                key: value
                for key, value in row.items()
                if key != "contamination"
            },
        }
        for row in sensitivity
    ]

    preferred = max(
        candidates,
        key=lambda row: (
            row["f1"],
            row["precision"],
            row["recall"],
        ),
    )

    return {
        "methods": pd.DataFrame(methods),
        "sensitivity": pd.DataFrame(sensitivity),
        "preferred": preferred,
        "eligible_anomalies": int(truth.sum()),
        "excluded_truth_ids": sorted(truth_ids - eligible_ids),
        "medians": medians,
        "mean": mean,
        "standard_deviation": standard_deviation,
        "lower_fence": lower,
        "upper_fence": upper,
    }
