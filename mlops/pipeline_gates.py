"""Release acceptance using the frozen training and test partitions."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score, mean_squared_error

from src.features import NUMERIC, CATEGORICAL, build_features

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

EXPECTED_COLUMNS = {
    "order_id", "customer_id", "restaurant_id", "order_ts",
    "city", "items", "order_value_inr", "distance_km",
    "prep_time_min", "rider_load", "weather", "payment_mode",
    "promo_used", "delivery_time_min", "cancelled",
    "refund_issued", "is_value_outlier",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def partitions():
    return tuple(
        pd.read_csv(ROOT / "data" / f"{name}.csv")
        for name in ("train", "test")
    )


def load_models():
    return tuple(
        joblib.load(ROOT / "models" / name)
        for name in ("eta_pipeline.joblib", "cancel_pipeline.joblib")
    )


def threshold():
    parameters = json.loads(
        (ROOT / "models/cancel_threshold.json").read_text()
    )
    values = [
        float(parameters[key])
        for key in ("threshold", "selected_threshold", "best_threshold")
        if key in parameters
    ]
    require(values and len(set(values)) == 1, "Ambiguous threshold")
    require(0 < values[0] < 1, "Invalid cancellation threshold")
    return values[0]


def probability(model, frame):
    classes = list(model.classes_)
    require(1 in classes, "Positive class missing")
    values = np.asarray(
        model.predict_proba(frame)[:, classes.index(1)],
        dtype=float,
    )
    require(np.isfinite(values).all(), "Non-finite probability")
    require(((values >= 0) & (values <= 1)).all(), "Probability outside [0, 1]")
    return values


def check_data(train, test, models, minority_share=0.05):
    require(0 < minority_share <= 0.5, "Invalid minority-share requirement")

    for name, frame in (("train", train), ("test", test)):
        require(set(frame.columns) == EXPECTED_COLUMNS, f"{name}: schema mismatch")
        require(len(frame) > 0, f"{name}: empty partition")
        require(frame.order_id.is_unique, f"{name}: duplicate order ID")
        require(set(frame.cancelled.unique()) == {0, 1}, f"{name}: target is not binary")
        require(frame["items"].gt(0).all(), f"{name}: non-positive items")
        require(frame.distance_km.dropna().gt(0).all(), f"{name}: invalid distance")

    require(
        not set(train.order_id).intersection(test.order_id),
        "Training and test partitions overlap",
    )

    share = float(train.cancelled.value_counts(normalize=True).min())
    require(share >= minority_share, f"Minority share {share:.6f} below requirement")

    details = {}

    for name, model in zip(("eta", "cancel"), models):
        step = model.named_steps["features"]
        require(model.steps[0][0] == "features", f"{name}: incorrect first step")
        require(step.func is build_features, f"{name}: training-serving feature skew")
        require("freq_counts" in step.kw_args, f"{name}: missing frozen frequencies")

        features = step.transform(train)

        require(
            tuple(features.columns) == NUMERIC + CATEGORICAL,
            f"{name}: expected exactly 20 engineered inputs",
        )

        constant = [
            column for column in features
            if features[column].nunique(dropna=True) <= 1
        ]

        require(not constant, f"{name}: constant features: {constant}")

        transformed = model.named_steps["preprocess"].transform(features)
        transformed = np.asarray(transformed, dtype=float)

        require(np.isfinite(transformed).all(), f"{name}: incomplete imputation")
        require(np.all(np.ptp(transformed, axis=0) > 0), f"{name}: constant transformed feature")

        estimator = model.named_steps["model"]
        require(
            transformed.shape[1] == estimator.n_features_in_,
            f"{name}: estimator feature-width mismatch",
        )

        details[name] = {
            "engineered_features": len(features.columns),
            "estimator_features": transformed.shape[1],
        }

    return {"minority_share": share, "feature_counts": details}


def check_models(train, test, models):
    eta_model, cancel_model = models

    eta = np.asarray(eta_model.predict(test), dtype=float)
    risk = probability(cancel_model, test)

    baseline = np.full(len(test), train.delivery_time_min.mean())

    baseline_rmse = float(
        np.sqrt(mean_squared_error(test.delivery_time_min, baseline))
    )
    eta_rmse = float(
        np.sqrt(mean_squared_error(test.delivery_time_min, eta))
    )
    improvement = 1 - eta_rmse / baseline_rmse

    prevalence = float(test.cancelled.mean())
    ap = float(average_precision_score(test.cancelled, risk))

    require(improvement >= 0.30, "ETA RMSE improvement below 30%")
    require(ap >= 2 * prevalence, "Cancellation average precision below twice prevalence")

    metrics = {
        "baseline_rmse": baseline_rmse,
        "eta_rmse": eta_rmse,
        "eta_improvement": improvement,
        "eta_mae": float(np.mean(np.abs(eta - test.delivery_time_min))),
        "cancel_prevalence": prevalence,
        "cancel_average_precision": ap,
        "cancel_threshold": threshold(),
    }

    return metrics, eta, risk


def check_outputs(eta, risk, flags):
    require(len(eta) == len(risk) == len(flags) > 0, "Prediction shape mismatch")
    require(np.isfinite(eta).all() and np.all(eta > 0), "Non-positive or invalid ETA")
    require(np.isfinite(risk).all(), "Non-finite cancellation probability")
    require(np.all((risk >= 0) & (risk <= 1)), "Probability outside [0, 1]")
    require(set(np.unique(flags)) <= {0, 1}, "Non-binary cancellation flags")


def evaluate(minority_share=0.05, corrupt=False):
    train, test = partitions()
    models = load_models()

    if corrupt:
        train = train.copy()
        train["items"] = 1

    data = check_data(train, test, models, minority_share)
    metrics, eta, risk = check_models(train, test, models)

    flags = (risk >= metrics["cancel_threshold"]).astype(int)
    check_outputs(eta, risk, flags)

    return data, metrics, eta, risk, flags


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minority-share", type=float, default=0.05)
    parser.add_argument("--deliberate-failure", action="store_true")
    args = parser.parse_args()

    try:
        data, metrics, _, _, _ = evaluate(
            args.minority_share,
            args.deliberate_failure,
        )
    except ValueError as exc:
        print(f"[FAIL] Release gate: {exc}")
        return 1

    print("[PASS] Data-quality gate", json.dumps(data))
    print("[PASS] Model gate", json.dumps(metrics))
    print("[PASS] Output gate")
    print("ALL RELEASE GATES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
