"""Order cleaning and training-only statistical transformations."""

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

MISSING_COLUMNS = (
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
)

NUMERIC_IMPUTATION_COLUMNS = MISSING_COLUMNS[:3]

CITIES = (
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune",
)

WEATHER = ("clear", "rain", "heavy_rain")

START_DATE = pd.Timestamp("2026-01-01 00:00")
END_DATE = pd.Timestamp("2026-04-30 23:59")


def missing_count(frame: pd.DataFrame) -> int:
    return int(frame.loc[:, list(MISSING_COLUMNS)].isna().sum().sum())


def standardise_city(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )


def parse_order_timestamp(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip()

    year_first = values.str.fullmatch(
        r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}",
        na=False,
    )
    day_first = values.str.fullmatch(
        r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}",
        na=False,
    )

    invalid = ~(year_first | day_first)

    if invalid.any():
        raise ValueError(
            f"Unsupported timestamp format in {int(invalid.sum())} rows"
        )

    parsed = pd.concat([
        pd.to_datetime(
            values.loc[year_first],
            format="%Y-%m-%d %H:%M",
            errors="raise",
        ),
        pd.to_datetime(
            values.loc[day_first],
            format="%d/%m/%Y %H:%M",
            errors="raise",
        ),
    ])

    return parsed.reindex(values.index)


def clean_orders(
    df: pd.DataFrame,
    *,
    audit: list | None = None,
) -> pd.DataFrame:
    """Apply the four prescribed cleaning steps without imputation."""

    frame = df.copy(deep=True)

    def record(stage: str) -> None:
        if audit is not None:
            audit.append(
                (stage, len(frame), missing_count(frame))
            )

    record("Raw orders")

    frame = frame.drop_duplicates(keep="first").reset_index(drop=True)
    record("1. Exact duplicate removal")

    frame["city"] = standardise_city(frame["city"])
    frame["weather"] = (
        frame["weather"]
        .astype("string")
        .str.strip()
        .replace("NA", pd.NA)
    )
    frame["payment_mode"] = (
        frame["payment_mode"].astype("string").str.strip()
    )
    record("2. String standardisation")

    frame["order_value_inr"] = (
        frame["order_value_inr"]
        .astype("string")
        .str.strip()
        .str.replace(r"^INR\s*", "", regex=True)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

    frame["order_ts"] = parse_order_timestamp(frame["order_ts"])
    record("3. Type correction")

    impossible = (
        frame["items"].eq(0)
        | frame["distance_km"].lt(0).fillna(False)
    )

    frame = frame.loc[~impossible].reset_index(drop=True)
    record("4. Impossible value removal")

    return frame


def assert_clean_orders(frame: pd.DataFrame) -> None:
    assert not frame.duplicated().any(), "Duplicate rows remain"
    assert frame["order_id"].is_unique, "Order identifiers are not unique"
    assert set(frame["city"].unique()) == set(CITIES), "Unexpected cities"
    assert frame["items"].ge(1).all(), "Invalid item count"
    assert frame["distance_km"].dropna().gt(0).all(), "Invalid distance"
    assert frame["order_ts"].notna().all(), "Unparsed timestamps"
    assert frame["order_ts"].between(START_DATE, END_DATE).all()
    assert is_numeric_dtype(frame["order_value_inr"])
    assert frame["order_value_inr"].notna().all()
    assert set(frame["weather"].dropna().unique()) <= set(WEATHER)
    assert set(frame["cancelled"].unique()) <= {0, 1}
    assert set(frame["promo_used"].unique()) <= {0, 1}


def flag_outliers(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """Estimate IQR fences on training orders and retain flagged rows."""

    quartiles = train["order_value_inr"].quantile([0.25, 0.75])
    q1 = float(quartiles.loc[0.25])
    q3 = float(quartiles.loc[0.75])

    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    def transform(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        values = result["order_value_inr"]

        result["is_value_outlier"] = (
            values.lt(lower) | values.gt(upper)
        ).astype(np.int8)

        return result

    return transform(train), transform(test), lower, upper


def impute_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit imputation values on training data and reuse them unchanged."""

    values = {}

    for column in NUMERIC_IMPUTATION_COLUMNS:
        median = train[column].median()

        if pd.isna(median):
            raise ValueError(f"Undefined training median: {column}")

        values[column] = float(median)

    mode = train["weather"].mode(dropna=True)

    if mode.empty:
        raise ValueError("Training weather mode is undefined")

    values["weather"] = str(mode.iloc[0])

    def transform(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()

        for column, value in values.items():
            result[column] = result[column].fillna(value)

        assert missing_count(result) == 0
        assert not result.isna().any().any(), "Unexpected missing values"

        return result

    return transform(train), transform(test), values
