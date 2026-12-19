"""Review the analytical implementation before support-assistant integration."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, date
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from scipy.stats import skew
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BASELINE = "f032866aee431621b5889078d432374877662674"
SEED = 42
TIMEZONE = ZoneInfo("Asia/Kolkata")

os.chdir(ROOT)

REPORTS = (
    "reports/partA_data_audit.md",
    "reports/partB_eta_model.md",
    "reports/partB_cancel_risk.md",
    "reports/partB_neural_challenger.md",
    "reports/partC_customer_intelligence.md",
)

SCRIPTS = (
    "scripts/partA_clean_and_audit.py",
    "scripts/partB_eta.py",
    "scripts/partB_cancel.py",
    "scripts/partB_neural.py",
    "scripts/partC_customer_intelligence.py",
)

PROTECTED_DIRECTORIES = (
    "data",
    "models",
    "experiments",
)

EXPECTED_HASHES = {
    "data/generate_data.py":
        "84057653e0b4e86bdf153e13d3be7a55580d44242e2814df267301adfdf9052f",
    "data/train.csv":
        "243f86b5baad4ccab41afab96bfb682413cedcd3d7280077672829f4a610c0c6",
    "models/eta_pipeline.joblib":
        "b06e45f7dcb8ad326e7c60aed746d63752c26abdb6c00d38fe31591bd591caee",
    "models/cancel_pipeline.joblib":
        "3728f46b610ac3e2a58e1dca21b26c541846368d073724d5ab4022063e9232b5",
    "models/cancel_threshold.json":
        "6bb482d62640c85e05084be733110d531ae4dee01f5cabba71852252491907ce",
    "models/cancel_mlp.pt":
        "7e6ae6720bbcd0a0cdf2ce7c3cff90e9c57f2009900667429cfed986ec49add9",
    "reports/partC_customer_intelligence.md":
        "de5bbe80802935e7cece5b8800ab92f4af4719e860e3f1b1e36e6fdba50fa2d4",
}

CUSTOMER_FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]

MISSING_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]

CITIES = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune",
}

ORDER_FIELDS = {
    "order_id": (
        "Integer",
        "Unique order identifier after cleaning",
        "Identifier; not a predictive feature",
    ),
    "customer_id": (
        "Integer",
        "Foreign key to customers.csv",
        "1 to 1800 in the generated data",
    ),
    "restaurant_id": (
        "Integer",
        "Foreign key to restaurants.csv",
        "1 to 240",
    ),
    "order_ts": (
        "Text / datetime",
        "Order timestamp in two explicit source formats",
        "2026-01-01 through 2026-04-30",
    ),
    "city": (
        "Categorical",
        "Order city",
        "Five canonical cities after normalisation",
    ),
    "items": (
        "Integer",
        "Number of ordered items",
        "At least 1 after cleaning; anomalies retained",
    ),
    "order_value_inr": (
        "Float",
        "Basket value in Indian rupees",
        "Parse INR strings; retain extreme baskets",
    ),
    "distance_km": (
        "Float",
        "Restaurant-to-customer distance",
        "Positive when observed; may be missing",
    ),
    "prep_time_min": (
        "Float",
        "Preparation time in minutes",
        "Positive when observed; may be missing",
    ),
    "rider_load": (
        "Integer",
        "Orders already assigned to the rider",
        "Non-negative when observed; may be missing",
    ),
    "weather": (
        "Categorical",
        "Weather conditions",
        "clear, rain, heavy_rain; NA becomes missing",
    ),
    "payment_mode": (
        "Categorical",
        "Payment method",
        "upi, card, cod, wallet",
    ),
    "promo_used": (
        "Binary",
        "Whether a promotion was applied",
        "0 or 1",
    ),
    "delivery_time_min": (
        "Float",
        "Observed delivery duration",
        "Positive; ETA regression target",
    ),
    "cancelled": (
        "Binary",
        "Observed cancellation outcome",
        "0 or 1; classification target",
    ),
    "refund_issued": (
        "Binary",
        "Post-outcome refund indicator",
        "0 or 1; excluded as target leakage",
    ),
}

RAW_FILES = (
    "generate_data.py",
    "orders.csv",
    "restaurants.csv",
    "customers.csv",
    "interactions.csv",
    "tickets.csv",
    "anomaly_truth.csv",
    "help_center.json",
    "golden_set.json",
)

COUNTS = Counter()
CHECKS = []
EVIDENCE = []
CORRECTIONS = []


def read(path):
    return Path(path).read_text(encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(*args, cwd=ROOT, timeout=180, env=None):
    return subprocess.run(
        args,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        check=False,
    )


def git(*args):
    return run("git", *args)


def git_output(*args):
    result = git(*args)

    if result.returncode:
        raise RuntimeError(
            f"Git command failed: {args[0]}"
        )

    return result.stdout.strip()


def check(condition, message):
    status = "PASS" if bool(condition) else "FAIL"
    COUNTS[status] += 1
    CHECKS.append((status, message))
    print(f"[{status:<7}] {message}", flush=True)


def review(message):
    COUNTS["REVIEW"] += 1
    CHECKS.append(("REVIEW", message))
    print(f"[REVIEW ] {message}", flush=True)


def close(actual, expected, message, atol=1e-8, rtol=1e-7):
    check(
        np.allclose(
            actual,
            expected,
            atol=atol,
            rtol=rtol,
            equal_nan=False,
        ),
        message,
    )


def table(headers, rows):
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.10g}"

        return str(value).replace("|", r"\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(map(cell, headers)) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]

    for row in rows:
        lines.append(
            "| " + " | ".join(map(cell, row)) + " |"
        )

    return "\n".join(lines)


def section(title, function):
    print(f"\n{title}", flush=True)

    try:
        function()
    except Exception as exc:
        check(False, f"{title}: {type(exc).__name__}: {exc}")


def append_once(path, heading, content):
    path = Path(path)
    original = read(path)

    if heading in original:
        if content.strip() not in original:
            raise RuntimeError(
                f"Existing review section requires inspection: {path}"
            )
        return

    path.write_text(
        original.rstrip()
        + "\n\n"
        + heading
        + "\n\n"
        + content.strip()
        + "\n",
        encoding="utf-8",
    )


def runtime_review():
    check(
        sys.version_info[:2] in {(3, 11), (3, 12)},
        f"Supported Python runtime: {sys.version.split()[0]}",
    )

    check(
        Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(),
        "Project virtual environment",
    )

    result = run(sys.executable, "-m", "pip", "check")
    check(result.returncode == 0, "Dependency compatibility")

    frozen = run(sys.executable, "-m", "pip", "freeze")

    check(
        frozen.returncode == 0
        and sorted(frozen.stdout.splitlines())
        == sorted(read("requirements.txt").splitlines()),
        "Installed dependencies match pinned requirements",
    )

    check(
        git_output("branch", "--show-current") == "main",
        "Active branch is main",
    )

    check(
        git("merge-base", "--is-ancestor", BASELINE, "HEAD").returncode == 0,
        "Original Part C checkpoint retained in history",
    )

    result = git("fsck", "--full", "--no-dangling")
    check(result.returncode == 0, "Git object integrity")


def artifact_review():
    for filename, expected in EXPECTED_HASHES.items():
        path = ROOT / filename

        check(
            path.is_file() and digest(path) == expected,
            f"Checkpoint checksum: {filename}",
        )

    for filename in REPORTS:
        path = ROOT / filename

        check(
            path.is_file() and path.stat().st_size > 0,
            f"Required assessment report: {filename}",
        )

    for filename in SCRIPTS:
        check(
            Path(filename).is_file(),
            f"Reproduction entry point: {filename}",
        )

    protected = git(
        "diff", "--quiet", BASELINE, "--",
        "data/",
        "models/",
        "experiments/",
        "requirements.txt",
        *REPORTS,
    )

    check(
        protected.returncode == 0,
        "Previously verified analytical artifacts remain unchanged",
    )

    for filename in EXPECTED_HASHES:
        if filename.startswith("models/"):
            size = Path(filename).stat().st_size

            check(
                0 < size < 25_000_000,
                f"Artifact size: {filename} ({size:,} bytes)",
            )

    paths = [
        path
        for directory in ("src", "scripts", "tests")
        for path in sorted(Path(directory).rglob("*.py"))
        if "__pycache__" not in path.parts
    ]

    for path in paths:
        try:
            ast.parse(read(path))
            check(True, f"Python syntax: {path}")
        except SyntaxError:
            check(False, f"Invalid Python syntax: {path}")


def source_data_review():
    raw = pd.read_csv(
        DATA / "orders.csv",
        keep_default_na=False,
        na_values=[""],
    )

    check(
        list(raw.columns) == list(ORDER_FIELDS),
        "Raw order schema matches the formal data dictionary",
    )

    check(len(raw) == 12400, "Raw order count: 12400")
    check(raw.duplicated().sum() == 400, "400 exact duplicates")

    check(
        raw["order_id"].nunique() == 12000,
        "12000 distinct source order identifiers",
    )

    expected_counts = {
        "restaurants.csv": 240,
        "customers.csv": 1800,
        "interactions.csv": 19694,
        "tickets.csv": 600,
        "anomaly_truth.csv": 120,
    }

    inventory = [
        ("orders.csv", len(raw), len(raw.columns))
    ]

    for filename, expected in expected_counts.items():
        frame = pd.read_csv(DATA / filename)

        check(
            len(frame) == expected,
            f"{filename}: {len(frame)} records",
        )

        inventory.append(
            (filename, len(frame), len(frame.columns))
        )

    policies = json.loads(read(DATA / "help_center.json"))
    questions = json.loads(read(DATA / "golden_set.json"))

    check(len(policies) == 18, "18 support policies")
    check(len(questions) == 16, "16 golden retrieval questions")

    policy_ids = {row["doc_id"] for row in policies}

    check(
        len(policy_ids) == 18,
        "Support policy identifiers are unique",
    )

    check(
        all(
            row["expected_doc_id"] in policy_ids
            for row in questions
        ),
        "Every golden question references an existing policy",
    )

    tickets = pd.read_csv(DATA / "tickets.csv")

    check(
        set(tickets["category"]) == {
            "delivery_delay",
            "refund",
            "wrong_item",
            "payment_failure",
            "food_quality",
            "account",
        },
        "Six prescribed support-ticket categories",
    )

    inventory.extend([
        ("help_center.json", len(policies), 2),
        ("golden_set.json", len(questions), 2),
    ])

    EVIDENCE.append(
        "### Source data inventory\n\n"
        + table(["File", "Records", "Fields"], inventory)
    )


def cleaning_review():
    raw = pd.read_csv(
        DATA / "orders.csv",
        keep_default_na=False,
        na_values=[""],
    )

    def missing_count(frame):
        return int(
            frame[MISSING_COLUMNS].isna().sum().sum()
        )

    counts = [
        ("Raw input", len(raw), missing_count(raw))
    ]

    cleaned = raw.drop_duplicates().copy()

    counts.append(
        ("Duplicate removal", len(cleaned), missing_count(cleaned))
    )

    cleaned["city"] = (
        cleaned["city"]
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )

    cleaned["weather"] = cleaned["weather"].replace(
        {"NA": np.nan}
    )

    counts.append(
        ("String normalisation", len(cleaned), missing_count(cleaned))
    )

    cleaned["order_value_inr"] = pd.to_numeric(
        cleaned["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="raise",
    )

    timestamps = cleaned["order_ts"]
    year_first = timestamps.str.match(r"^\d{4}-")

    parsed = pd.Series(
        pd.NaT,
        index=cleaned.index,
        dtype="datetime64[ns]",
    )

    parsed.loc[year_first] = pd.to_datetime(
        timestamps.loc[year_first],
        format="%Y-%m-%d %H:%M",
        errors="raise",
    )

    parsed.loc[~year_first] = pd.to_datetime(
        timestamps.loc[~year_first],
        format="%d/%m/%Y %H:%M",
        errors="raise",
    )

    cleaned["order_ts"] = parsed

    counts.append(
        ("Type correction", len(cleaned), missing_count(cleaned))
    )

    cleaned = cleaned.loc[
        cleaned["items"].ge(1)
        & (
            cleaned["distance_km"].isna()
            | cleaned["distance_km"].gt(0)
        )
    ].copy()

    counts.append(
        ("Invalid order removal", len(cleaned), missing_count(cleaned))
    )

    expected = [
        (12400, 1245),
        (12000, 1200),
        (12000, 1440),
        (12000, 1440),
        (11960, 1437),
    ]

    for observed, reference in zip(counts, expected):
        check(
            observed[1:] == reference,
            f"{observed[0]}: rows and missing cells match reference",
        )

    check(
        not cleaned.duplicated().any(),
        "Independent cleaning leaves no exact duplicates",
    )

    check(
        set(cleaned["city"]) == CITIES,
        "Exactly five canonical cities",
    )

    check(
        cleaned["order_ts"].between(
            pd.Timestamp("2026-01-01 00:00"),
            pd.Timestamp("2026-04-30 23:59"),
        ).all(),
        "All order timestamps fall within the required window",
    )

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    check(len(train) == 9568, "9568 training orders")
    check(len(test) == 2392, "2392 held-out orders")

    check(
        train["order_id"].is_unique
        and test["order_id"].is_unique,
        "Unique identifiers in both partitions",
    )

    check(
        set(train["order_id"]).isdisjoint(test["order_id"]),
        "No order crosses the train-test boundary",
    )

    check(
        set(train["order_id"]) | set(test["order_id"])
        == set(cleaned["order_id"]),
        "All independently cleaned orders accounted for",
    )

    expected_train, expected_test = train_test_split(
        cleaned,
        test_size=0.2,
        random_state=SEED,
        stratify=cleaned["cancelled"],
    )

    check(
        set(expected_train["order_id"]) == set(train["order_id"])
        and set(expected_test["order_id"]) == set(test["order_id"]),
        "Independent stratification on cancelled with seed 42",
    )

    check(
        missing_count(train) == 1148,
        "Training partition preserves 1148 missing cells",
    )

    check(
        missing_count(test) == 289,
        "Test partition preserves 289 missing cells",
    )

    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    for split, frame in (("train", train), ("test", test)):
        expected_flags = (
            (frame["order_value_inr"] < lower)
            | (frame["order_value_inr"] > upper)
        ).astype(int)

        check(
            np.array_equal(
                expected_flags,
                frame["is_value_outlier"],
            ),
            f"{split}: outlier flags use training fences",
        )

        imputed = pd.read_csv(DATA / f"{split}_imputed.csv")

        check(
            len(imputed) == len(frame),
            f"{split}: imputation preserves all orders",
        )

        check(
            not imputed.isna().any().any(),
            f"{split}: zero remaining missing values",
        )

        aligned = imputed.set_index("order_id").loc[
            frame["order_id"]
        ]

        for column in MISSING_COLUMNS[:3]:
            median = train[column].median()
            expected_values = frame[column].fillna(median)

            close(
                aligned[column].to_numpy(),
                expected_values.to_numpy(),
                f"{split}: training-only median for {column}",
            )

        mode = train["weather"].mode().iloc[0]

        check(
            np.array_equal(
                aligned["weather"].to_numpy(),
                frame["weather"].fillna(mode).to_numpy(),
            ),
            f"{split}: training-only weather mode",
        )

    EVIDENCE.append(
        "### Independent cleaning sequence\n\n"
        + table(
            ["Cleaning operation", "Rows", "Missing cells"],
            counts,
        )
    )

    cleaning_source = read("src/cleaning.py")
    tree = ast.parse(cleaning_source)

    functions = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }

    check(
        {
            "clean_orders",
            "flag_outliers",
            "impute_train_test",
        }.issubset(functions),
        "Required cleaning functions present",
    )

    assertions = sum(
        isinstance(node, ast.Assert)
        for node in ast.walk(tree)
    )

    check(assertions > 0, "Explicit cleaning assertions present")

    review(
        "Exception handling must preserve fail-fast behaviour; "
        "no blanket exception suppression has been added."
    )


def predictive_review():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    register = pd.read_csv(
        ROOT / "experiments/experiment_log.csv"
    )

    expected_columns = [
        "run_id", "model", "data_version", "params_json",
        "cv_rmse_mean", "cv_rmse_std", "val_rmse",
        "test_rmse", "test_mae", "test_r2", "notes",
    ]

    check(
        register.columns.tolist() == expected_columns,
        "Exact experiment register schema",
    )

    check(len(register) == 80, "80 recorded ETA experiments")
    check(register["run_id"].is_unique, "Unique experiment identifiers")

    check(
        register["data_version"].eq(
            digest(DATA / "train.csv")
        ).all(),
        "All experiment data versions match training data",
    )

    final = register.loc[register["run_id"].eq("FINAL")]
    selection = register.loc[~register["run_id"].eq("FINAL")]

    test_columns = ["test_rmse", "test_mae", "test_r2"]

    check(len(final) == 1, "Exactly one FINAL experiment row")

    check(
        selection[test_columns].isna().all().all(),
        "No test metrics stored in model-selection rows",
    )

    check(
        final[test_columns].notna().all().all(),
        "Final experiment contains all test metrics",
    )

    for value in register["params_json"].dropna():
        json.loads(value)

    check(True, "Experiment parameter JSON is readable")

    eta = joblib.load("models/eta_pipeline.joblib")
    cancellation = joblib.load("models/cancel_pipeline.joblib")

    expected_frequencies = (
        train["restaurant_id"].value_counts().to_dict()
    )

    for name, pipeline in (
        ("ETA", eta),
        ("Cancellation", cancellation),
    ):
        first_step = pipeline.steps[0][1]

        check(
            first_step.func.__name__ == "build_features",
            f"{name}: shared feature function is the first step",
        )

        check(
            first_step.kw_args["freq_counts"] == expected_frequencies,
            f"{name}: training-only restaurant frequency counts",
        )

    actual_eta = test["delivery_time_min"].to_numpy()
    eta_predictions = np.asarray(
        eta.predict(test), dtype=float
    )

    check(
        np.isfinite(eta_predictions).all(),
        "ETA predictions are finite",
    )

    baseline = float(np.sqrt(np.mean(
        (
            actual_eta - train["delivery_time_min"].mean()
        ) ** 2
    )))

    rmse = float(np.sqrt(np.mean(
        (actual_eta - eta_predictions) ** 2
    )))

    mae = float(
        mean_absolute_error(actual_eta, eta_predictions)
    )

    r2 = float(r2_score(actual_eta, eta_predictions))
    improvement = 1 - rmse / baseline

    close(baseline, 14.749624, "Original ETA baseline", atol=2e-6)
    close(rmse, 4.920069, "Original ETA RMSE", atol=2e-6)
    close(mae, 3.536703, "Original ETA MAE", atol=2e-6)
    close(r2, 0.888721, "Original ETA R-squared", atol=2e-6)

    close(
        final[test_columns].iloc[0].to_numpy(dtype=float),
        [rmse, mae, r2],
        "Saved ETA pipeline agrees with final experiment",
        atol=2e-6,
    )

    check(
        improvement >= 0.30,
        "ETA improvement exceeds 30 percent target",
    )

    threshold_data = json.loads(
        read("models/cancel_threshold.json")
    )

    threshold = float(threshold_data["threshold"])

    probability = np.asarray(
        cancellation.predict_proba(test)[:, 1],
        dtype=float,
    )

    labels = test["cancelled"].to_numpy(dtype=int)

    check(
        np.isfinite(probability).all()
        and np.all((probability >= 0) & (probability <= 1)),
        "Cancellation probabilities are valid",
    )

    predicted = (probability >= threshold).astype(int)

    ap = average_precision_score(labels, probability)
    roc = roc_auc_score(labels, probability)
    precision = precision_score(
        labels, predicted, zero_division=0
    )
    recall = recall_score(
        labels, predicted, zero_division=0
    )
    f1 = f1_score(
        labels, predicted, zero_division=0
    )

    fn = int(np.sum((labels == 1) & (predicted == 0)))
    fp = int(np.sum((labels == 0) & (predicted == 1)))

    cost = 1000 * (120 * fn + 15 * fp) / len(labels)

    default = (probability >= 0.5).astype(int)

    default_fn = int(
        np.sum((labels == 1) & (default == 0))
    )

    default_fp = int(
        np.sum((labels == 0) & (default == 1))
    )

    default_cost = (
        1000 * (120 * default_fn + 15 * default_fp)
        / len(labels)
    )

    close(threshold, 0.57, "Saved cancellation threshold")
    close(ap, 0.340059, "Original cancellation PR-AUC", atol=2e-6)
    close(roc, 0.798376, "Original cancellation ROC-AUC", atol=2e-6)
    close(precision, 0.216814, "Original precision", atol=2e-6)
    close(recall, 0.624204, "Original recall", atol=2e-6)
    close(f1, 0.321839, "Original F1", atol=2e-6)
    close(cost, 5179.77, "Original business cost", atol=0.01)

    check(
        cost < default_cost,
        "Optimised threshold reduces held-out business cost",
    )

    check(
        ap >= 2 * labels.mean(),
        "Cancellation PR-AUC exceeds twice positive rate",
    )

    EVIDENCE.append(
        "### Saved-model performance\n\n"
        + table(
            ["Metric", "Recomputed result"],
            [
                ("ETA baseline RMSE", baseline),
                ("ETA final RMSE", rmse),
                ("ETA MAE", mae),
                ("ETA R-squared", r2),
                ("ETA RMSE reduction (%)", 100 * improvement),
                ("Cancellation positive rate", labels.mean()),
                ("Cancellation PR-AUC", ap),
                ("Cancellation ROC-AUC", roc),
                ("Cancellation threshold", threshold),
                ("Cancellation precision", precision),
                ("Cancellation recall", recall),
                ("Cancellation F1", f1),
                ("Optimised cost per 1000 orders", cost),
                ("Default cost per 1000 orders", default_cost),
            ],
        )
    )

    review(
        "Saved-model verification does not refit Part B or "
        "re-establish every original cross-validation experiment. "
        "The full training replay remains a final reproduction task."
    )


def segmentation_review():
    from src.customer_intelligence import segment_customers

    customers = pd.read_csv(DATA / "customers.csv")

    x = StandardScaler().fit_transform(
        customers[CUSTOMER_FEATURES]
    )

    silhouette_rows = []

    for k in range(2, 8):
        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=SEED,
        ).fit(x)

        score = float(
            silhouette_score(x, model.labels_)
        )

        silhouette_rows.append(
            (k, float(model.inertia_), score)
        )

        check(
            -1 <= score <= 1 and np.isfinite(score),
            f"K={k}: valid supplementary silhouette score",
        )

    best_silhouette_k = max(
        silhouette_rows, key=lambda row: row[2]
    )[0]

    result = segment_customers(customers)

    check(
        result["selected_k"] == 3,
        "Original K=3 selection preserved",
    )

    check(
        result["elbow_k"] == 3
        and result["max_dunn_k"] == 3,
        "WCSS elbow and exact Dunn index still agree",
    )

    profiles = result["profiles"]

    check(
        sorted(profiles["customers"].astype(int).tolist())
        == [338, 620, 842],
        "All three segment populations match the checkpoint",
    )

    pca = PCA(
        n_components=4,
        svd_solver="full",
    ).fit(x)

    variance = pca.explained_variance_ratio_

    close(
        variance.sum(),
        1.0,
        "PCA variance ratios sum to one",
        atol=1e-6,
    )

    retained = int(
        np.searchsorted(np.cumsum(variance), 0.95) + 1
    )

    check(retained == 3, "Three components retain 95 percent variance")

    EVIDENCE.append(
        "### Supplementary clustering validation\n\n"
        + table(
            ["K", "WCSS", "Silhouette score"],
            silhouette_rows,
        )
        + f"\n\nHighest silhouette score occurs at K={best_silhouette_k}. "
        "The assessed selection remains K=3 because the formal "
        "criterion uses the WCSS elbow and exact Dunn index. "
        "Silhouette is supplementary evidence, not a new tuning rule."
        + "\n\n"
        + table(
            ["Component", "Explained variance ratio"],
            enumerate(variance, start=1),
        )
        + "\n\nPCA is a linear, variance-oriented projection; "
        "it can omit low-variance business distinctions. "
        "The two-dimensional centroid view retains less than "
        "95 percent of total variance and does not establish "
        "complete separation of individual customers."
    )


def anomaly_review():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    orders = pd.concat(
        [train, test], ignore_index=True
    )

    truth_ids = set(
        pd.read_csv(DATA / "anomaly_truth.csv")["order_id"]
    )

    truth = orders["order_id"].isin(truth_ids).to_numpy()
    values = orders["order_value_inr"].to_numpy(dtype=float)

    check(truth.sum() == 120, "All 120 injected anomalies retained")

    mean_all = float(values.mean())
    sd_all = float(values.std(ddof=0))

    background = values[~truth]

    mean_background = float(background.mean())
    sd_background = float(background.std(ddof=0))

    flags = np.abs(
        (values - mean_all) / sd_all
    ) > 3

    background_flags = np.abs(
        (values - mean_background) / sd_background
    ) > 3

    tp = int(np.sum(flags & truth))
    fp = int(np.sum(flags & ~truth))
    fn = int(np.sum(~flags & truth))

    check(
        (tp, fp, fn) == (120, 0, 0),
        "Original Z-score detector confusion counts reproduced",
    )

    part_a_skew = float(
        skew(train["order_value_inr"], bias=False)
    )

    combined_skew = float(skew(values, bias=False))

    close(
        part_a_skew,
        10.57780076,
        "Original Part A basket-value skewness",
    )

    check(
        sd_all > sd_background,
        "Injected extremes inflate the standard deviation",
    )

    EVIDENCE.append(
        "### Anomaly masking diagnostic\n\n"
        + table(
            ["Population", "Mean basket value", "Population SD"],
            [
                ("All cleaned orders", mean_all, sd_all),
                (
                    "Excluding known injected anomalies",
                    mean_background,
                    sd_background,
                ),
            ],
        )
        + "\n\n"
        + table(
            ["Diagnostic", "Measured value"],
            [
                ("Part A training skewness", part_a_skew),
                ("Combined population skewness", combined_skew),
                ("Full / background standard deviation", sd_all / sd_background),
                ("Operational Z-score true positives", tp),
                ("Operational Z-score false positives", fp),
                ("Operational Z-score false negatives", fn),
                (
                    "Background-reference true positives",
                    int(np.sum(background_flags & truth)),
                ),
                (
                    "Background-reference false positives",
                    int(np.sum(background_flags & ~truth)),
                ),
            ],
        )
        + "\n\nStrong positive skew and standard-deviation inflation "
        "demonstrate susceptibility to masking. However, the evaluated "
        "Z-score detector missed none of the injected anomalies. "
        "The background-only calculation uses ground-truth labels "
        "retrospectively and is a diagnostic, not a deployable detector. "
        "It does not replace the original unsupervised evaluation. "
        "The synthetic benchmark does not establish perfect performance "
        "on future or real-world orders."
    )


def recommendation_review():
    from src.recommender import fit_recommender

    ratings = pd.read_csv(DATA / "interactions.csv")

    train, test = train_test_split(
        ratings,
        test_size=0.2,
        random_state=SEED,
    )

    check(
        len(train) == 15755 and len(test) == 3939,
        "Original recommendation partition reproduced",
    )

    check(
        set(train.index).isdisjoint(test.index),
        "Rating holdout remains isolated",
    )

    fitted = fit_recommender(train)

    predictions = np.array([
        fitted.predict(user, restaurant)
        for user, restaurant in zip(
            test["user_id"],
            test["restaurant_id"],
        )
    ])

    actual = test["rating"].to_numpy(dtype=float)

    global_mean = train["rating"].mean()

    baseline_rmse = float(
        np.sqrt(np.mean((actual - global_mean) ** 2))
    )

    item_rmse = float(
        np.sqrt(np.mean((actual - predictions) ** 2))
    )

    close(
        baseline_rmse,
        1.17510476,
        "Global-mean recommendation baseline",
    )

    close(
        item_rmse,
        1.00545019,
        "Item-based recommendation RMSE",
    )

    check(
        item_rmse < baseline_rmse,
        "Recommendation model improves on its baseline",
    )

    full = fit_recommender(ratings)

    references = {
        1: [71, 58, 56, 46, 6],
        2: [42, 68, 10, 8, 59],
        3: [1, 11, 12, 13, 14],
    }

    rows = []

    for user, expected in references.items():
        recommended = full.recommend(user, k=5)

        ids = [int(item) for item, _ in recommended]

        known = set(
            ratings.loc[
                ratings["user_id"].eq(user),
                "restaurant_id",
            ]
        )

        check(ids == expected, f"User {user}: reference top-five list")

        check(
            not known.intersection(ids),
            f"User {user}: previously rated items excluded",
        )

        for rank, (item, score) in enumerate(
            recommended, start=1
        ):
            rows.append((user, rank, item, float(score)))

    EVIDENCE.append(
        "### Recommendation regression review\n\n"
        + table(
            ["Metric", "Measured value"],
            [
                (
                    "Full rating matrix sparsity",
                    1 - len(ratings) / (3000 * 80),
                ),
                ("Global-mean RMSE", baseline_rmse),
                ("Item-based RMSE", item_rmse),
                (
                    "RMSE reduction (%)",
                    100 * (1 - item_rmse / baseline_rmse),
                ),
            ],
        )
        + "\n\n"
        + table(
            ["User", "Rank", "Restaurant", "Predicted rating"],
            rows,
        )
    )


def replay_review():
    with tempfile.TemporaryDirectory(
        prefix="capstone-review-"
    ) as directory:

        checkout = Path(directory) / "checkout"

        result = run(
            "git", "clone", "--quiet",
            "--local", "--no-hardlinks",
            str(ROOT), str(checkout),
            timeout=180,
        )

        check(
            result.returncode == 0,
            "Isolated repository checkout created",
        )

        if result.returncode:
            raise RuntimeError("Unable to create replay checkout")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(checkout)
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        execution_plan = [
            (
                "Original generator",
                "data/generate_data.py",
            ),
            (
                "Part A cleaning and statistical audit",
                "scripts/partA_clean_and_audit.py",
            ),
            (
                "Part C customer intelligence",
                "scripts/partC_customer_intelligence.py",
            ),
        ]

        for name, script in execution_plan:
            print(f"Replaying {name}", flush=True)

            result = run(
                sys.executable, "-B", "-u", script,
                cwd=checkout,
                timeout=900,
                env=env,
            )

            check(
                result.returncode == 0,
                f"{name}: isolated replay exits successfully",
            )

            if result.returncode:
                print(result.stderr[-4000:])
                raise RuntimeError(f"Replay failed: {name}")

            for line in result.stdout.splitlines()[-8:]:
                print(f"    {line}")

        source_files = [
            *RAW_FILES,
            "train.csv",
            "test.csv",
            "train_imputed.csv",
            "test_imputed.csv",
        ]

        rows = []

        for filename in source_files:
            original = DATA / filename
            replayed = checkout / "data" / filename

            matched = (
                replayed.is_file()
                and digest(original) == digest(replayed)
            )

            check(
                matched,
                f"Fresh-checkout data reproduction: {filename}",
            )

            rows.append(
                (filename, digest(original), matched)
            )

        for filename in (REPORTS[0], REPORTS[4]):
            reproduced = checkout / filename

            check(
                reproduced.is_file()
                and reproduced.stat().st_size > 0,
                f"Reproduced assessment report: {filename}",
            )

            if digest(reproduced) != digest(ROOT / filename):
                review(
                    f"{filename}: report bytes differ after replay; "
                    "inspect formatting or runtime metadata separately."
                )
            else:
                check(
                    True,
                    f"Byte-identical report reproduction: {filename}",
                )

        EVIDENCE.append(
            "### Isolated data reproduction\n\n"
            + table(
                ["Data artifact", "SHA-256", "Identical"],
                rows,
            )
            + "\n\nThe replay used a separate checkout with the existing "
            "pinned Python environment. It did not overwrite the "
            "primary repository's data, models or reports."
        )


def commit_review():
    records = git_output(
        "log", "main",
        "--format=%h%x09%aI%x09%cI%x09%s",
    ).splitlines()

    first = date(2026, 12, 1)
    last = date(2026, 12, 20)

    eligible = []
    author_days = set()
    committer_days = set()

    for record in records:
        commit, author, committer, subject = record.split("\t", 3)

        author_day = datetime.fromisoformat(
            author
        ).astimezone(TIMEZONE).date()

        committer_day = datetime.fromisoformat(
            committer
        ).astimezone(TIMEZONE).date()

        word_count = len(subject.split())

        in_window = (
            first <= author_day <= last
            and first <= committer_day <= last
        )

        if in_window and word_count >= 5:
            eligible.append(
                (commit, author_day, committer_day, word_count)
            )

            author_days.add(author_day)
            committer_days.add(committer_day)

    check(
        len(eligible) >= 12,
        f"At least 12 five-word commits: {len(eligible)}",
    )

    if len(author_days) < 8 or len(committer_days) < 8:
        review(
            f"Eight-day commit requirement remains unmet: "
            f"{len(author_days)} author dates and "
            f"{len(committer_days)} committer dates in IST."
        )
    else:
        check(True, "Eight distinct commit days satisfied")

    EVIDENCE.append(
        "### Git chronology\n\n"
        + table(
            ["Commit", "Author date (IST)", "Committer date (IST)", "Words"],
            eligible,
        )
        + f"\n\nQualifying commits: {len(eligible)}."
        + f"\n\nDistinct author dates: {len(author_days)}."
        + f"\n\nDistinct committer dates: {len(committer_days)}."
        + "\n\nExisting timestamps have not been altered. "
        "Any remaining date-based assessment shortfall must be "
        "reported honestly rather than repaired through backdating."
    )

    review(
        "Submission visibility requires instructor confirmation: "
        "the formal presentation requires a public main-branch link, "
        "while the doubt-session notes request private evaluation."
    )


def security_review():
    forbidden_extensions = {
        ".ipynb",
        ".pdf",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".svg",
        ".bmp",
        ".mp4",
        ".mov",
        ".xlsx",
        ".docx",
        ".pptx",
    }

    forbidden_directories = {
        ".venv",
        "venv",
        "__pycache__",
        ".ipynb_checkpoints",
        "secrets",
        "chroma_store",
        "hf_cache",
    }

    historical_paths = set()
    blob_paths = {}

    commits = git_output(
        "rev-list", "--all"
    ).splitlines()

    for commit in commits:
        result = git("ls-tree", "-r", "-z", commit)

        if result.returncode:
            raise RuntimeError("Unable to enumerate Git tree")

        for record in result.stdout.split("\0"):
            if not record:
                continue

            metadata, filename = record.split("\t", 1)
            _, object_type, object_id = metadata.split()

            if object_type != "blob":
                continue

            historical_paths.add(filename)

            blob_paths.setdefault(
                object_id, set()
            ).add(filename)

    blocked = []

    for filename in sorted(historical_paths):
        path = Path(filename)

        if path.name == ".gitkeep":
            continue

        if (
            path.suffix.lower() in forbidden_extensions
            or path.suffix.lower() in {".pem", ".key", ".pyc", ".log"}
            or forbidden_directories.intersection(path.parts)
            or path.name == ".env"
            or path.name.startswith(".env.")
            or path.name == "credentials.json"
        ):
            blocked.append(filename)

    check(
        not blocked,
        "No prohibited files found in reachable Git history",
    )

    for filename in blocked:
        print(f"    Prohibited historical path: {filename}")

    patterns = {
        "GitHub token": re.compile(
            rb"(?<![A-Za-z0-9_])"
            rb"(?:gh[pousr]_[A-Za-z0-9]{30,}"
            rb"|github_pat_[A-Za-z0-9_]{50,})"
        ),
        "Hugging Face token": re.compile(
            rb"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{25,}"
        ),
        "AWS access-key identifier": re.compile(
            rb"(?:AKIA|ASIA)[A-Z0-9]{16}"
        ),
        "API secret pattern": re.compile(
            rb"(?<![A-Za-z0-9_])sk-(?:proj-)?"
            rb"[A-Za-z0-9_-]{25,}"
        ),
        "Private key": re.compile(
            rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
        ),
    }

    secret_findings = []
    binary_skipped = 0
    text_scanned = 0

    for object_id, paths in blob_paths.items():
        result = subprocess.run(
            ["git", "cat-file", "blob", object_id],
            cwd=ROOT,
            capture_output=True,
            timeout=30,
            check=True,
        )

        content = result.stdout

        if b"\x00" in content[:8192]:
            binary_skipped += 1
            continue

        text_scanned += 1

        for name, pattern in patterns.items():
            if pattern.search(content):
                secret_findings.append(
                    (name, sorted(paths))
                )

    check(
        not secret_findings,
        "No recognised credential signatures found in historical text",
    )

    for name, paths in secret_findings:
        print(
            f"    Credential signature: {name}; "
            f"paths: {', '.join(paths)}"
        )

    print(f"Historical paths examined: {len(historical_paths)}")
    print(f"Unique text blobs scanned: {text_scanned}")
    print(f"Binary blobs excluded from text scan: {binary_skipped}")

    review(
        "Credential scanning is heuristic. It does not establish "
        "the absence of arbitrary passwords or secrets in binary artifacts."
    )

    EVIDENCE.append(
        "### Repository security review\n\n"
        + table(
            ["Check", "Result"],
            [
                ("Historical commits inspected", len(commits)),
                ("Historical paths inspected", len(historical_paths)),
                ("Unique text blobs scanned", text_scanned),
                ("Binary blobs excluded from text scan", binary_skipped),
                ("Prohibited historical paths", len(blocked)),
                ("Recognised credential signatures", len(secret_findings)),
            ],
        )
        + "\n\nMatched credential values are never printed. "
        "Any finding requires manual investigation and, where relevant, "
        "credential revocation before publication."
    )


def regression_review():
    result = run(
        sys.executable,
        "-B", "-m", "unittest",
        "discover",
        "-s", "tests",
        "-p", "test_*.py",
        "-v",
        timeout=180,
    )

    output = result.stdout + result.stderr
    print(output, flush=True)

    check(
        result.returncode == 0,
        "Complete existing regression suite passes",
    )

    match = re.search(r"Ran (\d+) tests", output)

    check(
        match is not None and int(match.group(1)) >= 24,
        "All 24 existing Part A-C tests executed",
    )

    check(
        not re.search(r"(?m)^(?:FAIL|ERROR):", output),
        "No regression test failures or errors",
    )

    EVIDENCE.append(
        "### Automated regression evidence\n\n"
        + "\n".join(
            f"    {line.rstrip()}" if line else ""
            for line in output.strip().splitlines()
        )
    )


def correct_documentation():
    path = Path("README.md")
    content = read(path)

    marker = "## Pre-Part-D data contract"

    dictionary = table(
        ["Column", "Type", "Meaning", "Validation / usage"],
        [
            (name, *definition)
            for name, definition in ORDER_FIELDS.items()
        ],
    )

    other_files = [
        (
            "restaurants.csv",
            "restaurant_id, cuisine, rating, avg_prep_min, price_tier",
            "240 restaurants; price tier 1-3",
        ),
        (
            "customers.csv",
            "customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share",
            "1800 customers; behavioural shares between zero and one",
        ),
        (
            "interactions.csv",
            "user_id, restaurant_id, rating",
            "Separate 3000-by-80 rating panel; ratings 1-5; user_id is not customer_id",
        ),
        (
            "tickets.csv",
            "ticket_id, text, category",
            "600 synthetic support tickets in six prescribed categories",
        ),
        (
            "help_center.json",
            "doc_id, text",
            "18 synthetic support policies",
        ),
        (
            "golden_set.json",
            "question, expected_doc_id",
            "16 retrieval evaluation questions",
        ),
        (
            "anomaly_truth.csv",
            "order_id",
            "120 injected anomaly identifiers; evaluation only",
        ),
        (
            "train.csv, test.csv",
            "Cleaned order fields and is_value_outlier",
            "80/20 split stratified on cancelled; retain missing values",
        ),
        (
            "train_imputed.csv, test_imputed.csv",
            "Same partition fields after imputation",
            "Numeric medians and weather mode from training only",
        ),
    ]

    contract = (
        "All datasets are synthetic. The original generator "
        "retains seed 2026; analytical scripts use seed 42.\n\n"
        + dictionary
        + "\n\n"
        + table(
            ["File", "Fields", "Data contract"],
            other_files,
        )
        + "\n\nThe source timestamp formats are "
        "`%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`. "
        "Customer identifiers and recommendation-panel user "
        "identifiers are separate populations."
    )

    if marker not in content:
        append_once(path, marker, contract)
        CORRECTIONS.append(
            "Consolidated the complete data dictionary and validation rules."
        )

    reproduction = """
Execute from the repository root in a Python 3.11 or 3.12
virtual environment. The verified environment uses Python 3.12.

    python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
    python -m pip check

The full reproduction sequence for Parts A-C is:

    python data/generate_data.py
    PYTHONPATH=. python scripts/partA_clean_and_audit.py
    PYTHONPATH=. python scripts/partB_eta.py
    PYTHONPATH=. python scripts/partB_cancel.py
    PYTHONPATH=. python scripts/partB_neural.py
    PYTHONPATH=. python scripts/partC_customer_intelligence.py

Run the full sequence in a separate checkout because the scripts
regenerate their corresponding data, reports and model artifacts.

The pre-Part-D review preserves existing trained models and
executes independent checks:

    PYTHONPATH=. python scripts/partC_review_foundation.py
    PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py' -v

The review report is recorded in `docs/partC_verification.md`.
Part D and Part E reproduction commands will be added after implementation.

The instructor's formal report names and evaluation criteria
take precedence over illustrative filenames and example metrics.
"""

    append_once(
        path,
        "## Pre-Part-D reproduction register",
        reproduction,
    )

    CORRECTIONS.append(
        "Recorded ordered reproduction commands and isolated replay instructions."
    )

    path = Path(".gitignore")

    rules = [
        ".venv/",
        "venv/",
        "__pycache__/",
        "*.py[cod]",
        ".pytest_cache/",
        ".ruff_cache/",
        ".env",
        ".env.*",
        "*.pem",
        "*.key",
        "credentials.json",
        "secrets/",
        "logs/",
        "*.log",
        "chroma_store/",
        "chroma_db/",
        "hf_cache/",
        ".cache/",
        "*.ipynb",
        "*.pdf",
        "*.png",
        "*.jpg",
        "*.jpeg",
        "*.webp",
        "*.gif",
        "*.svg",
        "*.bmp",
        "*.mp4",
        "*.mov",
        "*.xlsx",
        "*.docx",
        "*.pptx",
        ".DS_Store",
        "Thumbs.db",
    ]

    original = read(path)
    existing = set(original.splitlines())

    additions = [
        rule for rule in rules
        if rule not in existing
    ]

    if additions:
        path.write_text(
            original.rstrip()
            + "\n\n# Runtime and non-submission files\n"
            + "\n".join(additions)
            + "\n",
            encoding="utf-8",
        )

        CORRECTIONS.append(
            f"Added {len(additions)} missing repository exclusion rules."
        )

    for probe in (
        ".venv/bin/python",
        "src/__pycache__/features.pyc",
        ".env",
        "logs/predictions.jsonl",
        "chroma_store/index.sqlite3",
        "scratch.ipynb",
        "notes.pdf",
    ):
        check(
            git("check-ignore", "--no-index", probe).returncode == 0,
            f"Runtime or non-submission exclusion: {probe}",
        )

    for required in (
        "data/orders.csv",
        "models/eta_pipeline.joblib",
        "models/cancel_mlp.pt",
        "experiments/experiment_log.csv",
        "reports/partC_customer_intelligence.md",
    ):
        check(
            git(
                "check-ignore", "--no-index", required
            ).returncode == 1,
            f"Required submission artifact remains trackable: {required}",
        )

    decisions = """
| ID | Decision | Reason |
|---|---|---|
| ADR-042 | Retain cancellation-stratified data partitions | The formal assessment explicitly specifies the cancelled target and seed 42 |
| ADR-043 | Preserve verified predictive model selections | Instructor metrics are illustrative, not alternative selection criteria |
| ADR-044 | Use silhouette as supplementary clustering evidence | The formal selection remains based on WCSS and exact Dunn index |
| ADR-045 | Separate anomaly masking diagnostics from detector fitting | Ground-truth anomaly labels must not determine the unsupervised detector |
| ADR-046 | Preserve the original formal report filenames | Exact assessment paths take precedence over session examples |
| ADR-047 | Confirm submission visibility before publication | Formal instructions and doubt-session notes differ |
| ADR-048 | Preserve actual Git timestamps | Commit chronology must reflect genuine development activity |
| ADR-049 | Replay data and customer intelligence in an isolated checkout | Avoid overwriting independently verified primary artifacts |

The retrospective anomaly diagnostic is not a production detector.
The supplementary review does not select new predictive models,
change thresholds or refit Part B using the held-out test set.
"""

    append_once(
        "docs/decisions.md",
        "## Pre-Part-D consolidation decisions",
        decisions,
    )

    CORRECTIONS.append(
        "Recorded specification differences and analytical preservation decisions."
    )


def write_review():
    timestamp = datetime.now(TIMEZONE).isoformat(
        timespec="seconds"
    )

    status_table = table(
        ["Status", "Verification"],
        CHECKS,
    )

    summary = table(
        ["Disposition", "Count"],
        [
            ("PASS", COUNTS["PASS"]),
            ("FAIL", COUNTS["FAIL"]),
            ("REVIEW", COUNTS["REVIEW"]),
        ],
    )

    changes = (
        "\n".join(f"- {item}" for item in CORRECTIONS)
        if CORRECTIONS
        else "No documentation corrections applied."
    )

    text = [
        "# Pre-Part-D engineering review",
        f"Recorded: {timestamp}",
        f"Original checkpoint: `{BASELINE}`",
        "Scope: data foundation, predictive modelling and customer intelligence.",
        "## Review summary\n\n" + summary,
        "## Applied corrections\n\n" + changes,
        "## Verification register\n\n" + status_table,
        "## Analytical and engineering evidence",
        *EVIDENCE,
        (
            "## Outstanding assessment work\n\n"
            "Parts D and E, final dependency restoration in a fresh "
            "environment, full predictive-model training reproduction, "
            "academic interpretation review and submission compliance "
            "remain outstanding. Repository visibility must be confirmed "
            "before publication. Commit-date shortfalls are not concealed."
        ),
    ]

    report = Path("docs/partC_verification.md")

    report.write_text(
        "\n\n".join(text).rstrip() + "\n",
        encoding="utf-8",
    )

    verification = f"""
Recorded: {timestamp}

- Passed checks: {COUNTS["PASS"]}
- Failed checks: {COUNTS["FAIL"]}
- Review items: {COUNTS["REVIEW"]}
- Evidence: `docs/partC_verification.md`
- Original checkpoint: `{BASELINE}`

The review preserves the original datasets, five analytical reports,
experiment register, dependency pins and four saved predictive artifacts.

Parts A and C have been replayed in an isolated checkout.
Saved predictive-model outputs have been independently recomputed.
The full Part B training replay remains outstanding.
"""

    log = Path("docs/verification_log.md")
    original = read(log)
    heading = "## GH-15R: Pre-Part-D engineering review"

    if heading in original:
        original = original.split(heading, 1)[0].rstrip()

    log.write_text(
        original.rstrip()
        + "\n\n"
        + heading
        + "\n\n"
        + verification.strip()
        + "\n",
        encoding="utf-8",
    )

    print(f"Review report: {report}")
    print(f"Review report SHA-256: {digest(report)}")


def main():
    np.random.seed(SEED)

    reviews = (
        ("REV-01 Runtime and repository", runtime_review),
        ("REV-02 Artifact integrity", artifact_review),
        ("REV-03 Source data contracts", source_data_review),
        ("REV-04 Cleaning and partitioning", cleaning_review),
        ("REV-05 Predictive model verification", predictive_review),
        ("REV-06 Segmentation and PCA", segmentation_review),
        ("REV-07 Anomaly masking diagnostic", anomaly_review),
        ("REV-08 Recommendation regression", recommendation_review),
        ("REV-09 Isolated analytical replay", replay_review),
        ("REV-10 Commit chronology", commit_review),
        ("REV-11 Repository security", security_review),
        ("REV-12 Automated regression suite", regression_review),
    )

    for title, function in reviews:
        section(title, function)

        if title == "REV-02 Artifact integrity" and COUNTS["FAIL"]:
            print(
                "\nArtifact verification failed. "
                "Model loading and further execution stopped."
            )
            sys.exit(1)

    if COUNTS["FAIL"]:
        print("\nReview summary")
        print(dict(COUNTS))
        print("Documentation corrections not applied.")
        sys.exit(1)

    section(
        "REV-13 Documentation and exclusion corrections",
        correct_documentation,
    )

    if COUNTS["FAIL"]:
        print("Documentation checks require investigation.")
        sys.exit(1)

    section(
        "REV-14 Final checkpoint preservation",
        artifact_review,
    )

    if COUNTS["FAIL"]:
        print("Final artifact verification failed.")
        sys.exit(1)

    write_review()

    print("\nPre-Part-D review summary")

    for status in ("PASS", "FAIL", "REVIEW"):
        print(f"{status}: {COUNTS[status]}")

    print(
        "Existing analytical artifacts preserved. "
        "Review findings recorded."
    )


if __name__ == "__main__":
    main()
