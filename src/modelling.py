"""Shared evaluation, cost calculation and artifact utilities."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 42

FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15

LOG_COLUMNS = [
    "run_id", "model", "data_version", "params_json",
    "cv_rmse_mean", "cv_rmse_std", "val_rmse",
    "test_rmse", "test_mae", "test_r2", "notes",
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_partitions():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    assert len(train) == 9568
    assert len(test) == 2392
    assert train["order_id"].is_unique
    assert test["order_id"].is_unique
    assert set(train["order_id"]).isdisjoint(test["order_id"])

    return train, test


def table(headers, rows):
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.8g}"
        return str(value).replace("|", r"\|").replace("\n", " ")

    return "\n".join([
        "| " + " | ".join(map(cell, headers)) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *[
            "| " + " | ".join(map(cell, row)) + " |"
            for row in rows
        ],
    ])


def frame_table(frame):
    return table(
        frame.columns,
        frame.itertuples(index=False, name=None),
    )


def write_report(filename, sections):
    path = REPORTS / filename
    path.write_text(
        "\n\n".join(map(str, sections)) + "\n",
        encoding="utf-8",
    )


def serialise_pipeline(model, path):
    joblib.dump(model, path, compress=3)

    size = path.stat().st_size

    assert size < 25_000_000, (
        f"Model exceeds 25 MB: {path.name}"
    )

    return digest(path), size


def regression_metrics(y, prediction):
    return {
        "rmse": float(root_mean_squared_error(y, prediction)),
        "mae": float(mean_absolute_error(y, prediction)),
        "r2": float(r2_score(y, prediction)),
    }


def classification_metrics(y, probability, threshold):
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)

    prediction = (probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, prediction, labels=[0, 1]
    ).ravel()

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    np.testing.assert_allclose(
        [precision, recall, f1],
        [
            precision_score(y, prediction, zero_division=0),
            recall_score(y, prediction, zero_division=0),
            f1_score(y, prediction, zero_division=0),
        ],
        atol=1e-12,
        rtol=0,
    )

    cost = (
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    ) * 1000 / len(y)

    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "cost_per_1000": float(cost),
    }


def threshold_sweep(y, probability):
    thresholds = np.arange(5, 96, dtype=int) / 100

    results = [
        classification_metrics(y, probability, threshold)
        for threshold in thresholds
    ]

    best = min(
        results,
        key=lambda row: (
            row["cost_per_1000"],
            -row["recall"],
            row["threshold"],
        ),
    )

    assert len(results) == 91

    return best, results


def save_json(path, payload):
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def leakage_table(*, classifier=False):
    from src.features import EXCLUDED

    rows = list(EXCLUDED.items())

    if classifier:
        rows = [
            (
                name,
                "Classification target; unknown at order time."
                if name == "cancelled" else reason,
            )
            for name, reason in rows
        ]

    rows.extend([
        (
            "prep_time_min",
            "Retained under the assumption that an estimated "
            "preparation time is supplied at prediction time.",
        ),
        (
            "rider_load",
            "Retained under the assumption that current rider "
            "workload is available from dispatch telemetry.",
        ),
    ])

    return table(("Column", "Decision and availability"), rows)
