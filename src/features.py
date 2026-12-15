"""Order-time feature construction and estimator preprocessing."""

from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

NUMERIC = (
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "hour",
    "peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "restaurant_rating",
    "restaurant_avg_prep",
    "rain_distance",
)

CATEGORICAL = (
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "price_tier",
    "distance_band",
)

EXCLUDED = {
    "order_id": "Identifier without a stable predictive interpretation.",
    "customer_id": "Excluded to limit identity memorisation.",
    "restaurant_id": "Replaced by frequency and restaurant attributes.",
    "order_ts": "Replaced by hour, peak and cyclical features.",
    "delivery_time_min": "ETA target; unavailable at order time.",
    "cancelled": "Cancellation outcome; unavailable at order time.",
    "refund_issued": "Post-outcome information; direct leakage risk.",
    "is_value_outlier": "Excluded to avoid precomputed transformation dependence.",
}


def build_features(
    df: pd.DataFrame,
    freq_counts: dict,
    *,
    include_leakage: bool = False,
) -> pd.DataFrame:
    result = pd.DataFrame(index=df.index)

    ids = pd.to_numeric(df["restaurant_id"], errors="raise")

    restaurants = pd.read_csv(
        ROOT / "data" / "restaurants.csv"
    ).set_index("restaurant_id")

    if not restaurants.index.is_unique:
        raise ValueError("Duplicate restaurant identifiers")

    attributes = restaurants.reindex(ids.to_numpy())

    for name in (
        "items", "order_value_inr", "distance_km",
        "prep_time_min", "rider_load", "promo_used",
    ):
        result[name] = pd.to_numeric(
            df[name], errors="raise"
        ).astype(float)

    timestamps = pd.to_datetime(
        df["order_ts"],
        format="mixed",
        errors="raise",
    )

    hour = timestamps.dt.hour.astype(float)

    result["hour"] = hour
    result["peak_hour"] = hour.between(19, 21).astype(float)
    result["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    result["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    result["restaurant_frequency"] = (
        ids.map(freq_counts).fillna(0).astype(float)
    )

    result["restaurant_rating"] = attributes["rating"].to_numpy(
        dtype=float
    )
    result["restaurant_avg_prep"] = attributes["avg_prep_min"].to_numpy(
        dtype=float
    )

    weather = df["weather"].astype("string").replace("NA", pd.NA)
    raining = weather.isin(["rain", "heavy_rain"]).astype(float)

    result["rain_distance"] = (
        result["distance_km"] * raining
    ).where(weather.notna(), np.nan)

    result["city"] = (
        df["city"].astype("string").str.strip().str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    result["weather"] = weather
    result["payment_mode"] = df["payment_mode"]

    result["cuisine"] = attributes["cuisine"].to_numpy()
    result["price_tier"] = attributes["price_tier"].to_numpy()

    result["distance_band"] = pd.cut(
        result["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"],
    )

    for name in CATEGORICAL:
        values = result[name].astype(object)
        result[name] = values.where(pd.notna(values), np.nan)

    if include_leakage:
        for name in ("refund_issued", "delivery_time_min"):
            result[name] = pd.to_numeric(
                df[name], errors="raise"
            ).astype(float)

    return result


def make_preprocessor(
    *,
    linear: bool,
    include_leakage: bool = False,
) -> ColumnTransformer:
    numeric = list(NUMERIC)

    if include_leakage:
        numeric.extend(["refund_issued", "delivery_time_min"])

    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        (
            "encode",
            OneHotEncoder(
                drop="first" if linear else None,
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        ("cat", categorical_pipeline, list(CATEGORICAL)),
    ], remainder="drop", sparse_threshold=0)


def make_pipeline(
    estimator,
    freq_counts: dict,
    *,
    linear: bool = False,
    oversample: bool = False,
    include_leakage: bool = False,
):
    kwargs = {"freq_counts": freq_counts}

    if include_leakage:
        kwargs["include_leakage"] = True

    steps = [
        (
            "features",
            FunctionTransformer(
                build_features,
                kw_args=kwargs,
                validate=False,
            ),
        ),
        (
            "preprocess",
            make_preprocessor(
                linear=linear,
                include_leakage=include_leakage,
            ),
        ),
    ]

    if oversample:
        steps.append(
            ("smote", SMOTE(random_state=SEED))
        )

    steps.append(("model", estimator))

    pipeline_class = SamplingPipeline if oversample else Pipeline

    return pipeline_class(steps)


def transform_features(pipeline, df: pd.DataFrame) -> np.ndarray:
    features = pipeline.named_steps["features"].transform(df)
    transformed = pipeline.named_steps["preprocess"].transform(features)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    result = np.asarray(transformed, dtype=float)

    if not np.isfinite(result).all():
        raise ValueError("Non-finite preprocessed features")

    return result


def feature_names(pipeline) -> np.ndarray:
    return pipeline.named_steps["preprocess"].get_feature_names_out()
