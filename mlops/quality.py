"""Data integrity, model acceptance, drift and group evaluation."""

from pathlib import Path
from statistics import NormalDist

import joblib
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
)

from app.main import probability, selected_threshold


NUMERIC = (
    "distance_km",
    "prep_time_min",
    "rider_load",
    "items",
    "order_value_inr",
)

REQUIRED = {
    "order_id", "customer_id", "restaurant_id",
    "order_ts", "city", "weather", "payment_mode",
    "promo_used", "delivery_time_min", "cancelled",
    *NUMERIC,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def partitions():
    frames = []

    for name in ("train_imputed.csv", "test_imputed.csv"):
        frame = pd.read_csv(Path("data") / name)

        frame["order_ts"] = pd.to_datetime(
            frame["order_ts"],
            format="ISO8601",
            errors="raise",
        )

        frames.append(frame)

    return tuple(frames)


def data_gate(train, test):
    for name, frame in (("train", train), ("test", test)):
        require(
            REQUIRED <= set(frame.columns),
            f"{name}: required columns missing",
        )

        require(len(frame) > 0, f"{name}: empty partition")

        require(
            frame.order_id.is_unique,
            f"{name}: duplicate order identifiers",
        )

        require(
            not frame[list(REQUIRED)].isna().any().any(),
            f"{name}: missing required values",
        )

        values = frame[list(NUMERIC)].to_numpy(dtype=float)

        require(
            np.isfinite(values).all(),
            f"{name}: non-finite numeric values",
        )

        for column in (
            "distance_km", "prep_time_min", "items",
            "delivery_time_min",
        ):
            require(
                frame[column].gt(0).all(),
                f"{name}: invalid {column}",
            )

        for column in ("rider_load", "order_value_inr"):
            require(
                frame[column].ge(0).all(),
                f"{name}: invalid {column}",
            )

        require(
            frame.cancelled.isin([0, 1]).all(),
            f"{name}: invalid target",
        )

        require(
            frame.promo_used.isin([0, 1]).all(),
            f"{name}: invalid promotion flag",
        )

        require(
            frame.weather.isin(
                ["clear", "rain", "heavy_rain"]
            ).all(),
            f"{name}: invalid weather",
        )

    require(
        not set(train.order_id).intersection(test.order_id),
        "Training and test order identifiers overlap",
    )

    return True


def artifact_gate(directory=Path("models")):
    names = (
        "eta_pipeline.joblib",
        "cancel_pipeline.joblib",
        "cancel_threshold.json",
        "cancel_mlp.pt",
        "partD_answerability.json",
    )

    for name in names:
        path = directory / name

        require(
            path.is_file(),
            f"Missing artifact: {name}",
        )

        require(
            0 < path.stat().st_size < 25_000_000,
            f"Invalid artifact size: {name}",
        )

    return True


def output_gate(eta, cancellation):
    eta = np.asarray(eta, dtype=float)
    cancellation = np.asarray(cancellation, dtype=float)

    require(
        eta.ndim == cancellation.ndim == 1
        and len(eta) == len(cancellation)
        and len(eta) > 0,
        "Prediction shape mismatch",
    )

    require(
        np.isfinite(eta).all() and np.all(eta > 0),
        "Invalid delivery-time prediction",
    )

    require(
        np.isfinite(cancellation).all()
        and np.all((cancellation >= 0) & (cancellation <= 1)),
        "Invalid cancellation probability",
    )

    return True


def model_gate(train, test):
    artifact_gate()

    eta_model = joblib.load(
        "models/eta_pipeline.joblib"
    )

    cancellation_model = joblib.load(
        "models/cancel_pipeline.joblib"
    )

    eta = np.asarray(
        eta_model.predict(test), dtype=float
    )

    risk = probability(cancellation_model, test)

    output_gate(eta, risk)

    baseline = np.full(
        len(test),
        train.delivery_time_min.mean(),
    )

    baseline_mae = mean_absolute_error(
        test.delivery_time_min, baseline
    )

    eta_mae = mean_absolute_error(
        test.delivery_time_min, eta
    )

    improvement = 1 - eta_mae / baseline_mae

    prevalence = float(test.cancelled.mean())

    average_precision = average_precision_score(
        test.cancelled, risk
    )

    require(
        improvement >= 0.30,
        "ETA improvement below the 30% requirement",
    )

    require(
        average_precision > prevalence,
        "Cancellation model below its no-skill baseline",
    )

    metrics = {
        "mean_baseline_mae": float(baseline_mae),
        "eta_mae": float(eta_mae),
        "eta_improvement": float(improvement),
        "cancellation_prevalence": prevalence,
        "cancellation_average_precision": float(
            average_precision
        ),
        "frozen_threshold": selected_threshold(),
    }

    return metrics, eta, risk


def expected_failure(name, operation):
    try:
        operation()
    except ValueError as exc:
        return name, "FAIL AS EXPECTED", str(exc)

    raise RuntimeError(
        f"Deliberate failure was not detected: {name}"
    )


def release_gates(train, test):
    data_gate(train, test)
    artifact_gate()

    metrics, eta, risk = model_gate(train, test)

    output_gate(eta, risk)

    corrupt = test.copy()
    corrupt.loc[
        corrupt.index[0], "distance_km"
    ] = -1.0

    evidence = [
        ("Data", "PASS", "Schema, ranges and partition separation"),
        ("Model", "PASS", "Artifact and baseline performance checks"),
        ("Output", "PASS", "Finite ETA and bounded probabilities"),
        expected_failure(
            "Data",
            lambda: data_gate(train, corrupt),
        ),
        expected_failure(
            "Model",
            lambda: artifact_gate(
                Path("models/__deliberately_missing__")
            ),
        ),
        expected_failure(
            "Output",
            lambda: output_gate([30.0], [1.5]),
        ),
    ]

    return evidence, metrics, eta, risk


def psi(reference, candidate, bins=10):
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)

    edges = np.unique(np.quantile(
        reference,
        np.linspace(0, 1, bins + 1),
    ))

    if len(edges) < 2:
        edges = np.array([
            -np.inf, reference[0], np.inf
        ])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

    first = np.histogram(reference, bins=edges)[0] + 0.5
    second = np.histogram(candidate, bins=edges)[0] + 0.5

    p = first / first.sum()
    q = second / second.sum()

    return float(np.sum((q - p) * np.log(q / p)))


def drift_report(train, test):
    columns = (
        "distance_km",
        "prep_time_min",
        "rider_load",
        "order_value_inr",
    )

    shifted = test.copy()

    shifted["distance_km"] += 5.0
    shifted["prep_time_min"] += 10.0
    shifted["order_value_inr"] *= 1.5

    alpha = 0.05 / len(columns)

    rows = []

    for name, candidate in (
        ("Original test", test),
        ("Deliberately shifted", shifted),
    ):
        for column in columns:
            result = ks_2samp(
                train[column],
                candidate[column],
            )

            index = psi(
                train[column],
                candidate[column],
            )

            warning = (
                index >= 0.10
                or result.pvalue < alpha
            )

            rows.append((
                name,
                column,
                float(result.statistic),
                float(result.pvalue),
                index,
                "REVIEW" if warning else "STABLE",
            ))

    require(
        any(
            row[0] == "Deliberately shifted"
            and row[-1] == "REVIEW"
            for row in rows
        ),
        "Deliberate distribution shift was not detected",
    )

    return rows


def rate(numerator, denominator):
    if denominator == 0:
        return None

    return numerator / denominator


def wilson(successes, count):
    if count == 0:
        return None, None

    z = NormalDist().inv_cdf(0.975)
    p = successes / count

    denominator = 1 + z * z / count

    centre = (
        p + z * z / (2 * count)
    ) / denominator

    radius = (
        z * np.sqrt(
            p * (1 - p) / count
            + z * z / (4 * count * count)
        )
    ) / denominator

    return max(0, centre - radius), min(1, centre + radius)


def fairness_report(test, eta, risk, threshold):
    frame = test.reset_index(drop=True).copy()

    frame["eta_prediction"] = eta
    frame["predicted_cancelled"] = (
        risk >= threshold
    ).astype(int)

    rows = []

    for city, group in frame.groupby("city", sort=True):
        truth = group.cancelled.to_numpy()
        prediction = group.predicted_cancelled.to_numpy()

        positives = int(np.sum(truth == 1))
        negatives = int(np.sum(truth == 0))

        tp = int(np.sum((truth == 1) & (prediction == 1)))
        fp = int(np.sum((truth == 0) & (prediction == 1)))

        errors = (
            group.eta_prediction
            - group.delivery_time_min
        )

        low, high = wilson(tp, positives)

        rows.append((
            city,
            len(group),
            positives,
            float(errors.abs().mean()),
            float(errors.mean()),
            rate(tp, positives),
            rate(fp, negatives),
            low,
            high,
        ))

    return rows
