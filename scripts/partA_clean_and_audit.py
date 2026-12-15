"""Create reproducible order partitions and the Part A statistical audit."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (
    CITIES,
    END_DATE,
    MISSING_COLUMNS,
    START_DATE,
    WEATHER,
    assert_clean_orders,
    clean_orders,
    flag_outliers,
    impute_train_test,
    missing_count,
    parse_order_timestamp,
    standardise_city,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORT = ROOT / "reports" / "partA_data_audit.md"

SEED = 42
ALPHA = 0.05
TARGET = "delivery_time_min"

RAW_FILES = (
    "generate_data.py",
    "restaurants.csv",
    "customers.csv",
    "orders.csv",
    "anomaly_truth.csv",
    "interactions.csv",
    "tickets.csv",
    "help_center.json",
    "golden_set.json",
)

ORDER_COLUMNS = (
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
    "delivery_time_min",
    "cancelled",
    "refund_issued",
)


def read_orders(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        keep_default_na=False,
        na_values=[""],
    )


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_manifest() -> dict:
    return {name: digest(DATA / name) for name in RAW_FILES}


def format_cell(value) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{value:.8g}"

    return str(value).replace("|", r"\|").replace("\n", " ")


def markdown_table(headers, rows) -> str:
    lines = [
        "| " + " | ".join(map(format_cell, headers)) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]

    lines.extend(
        "| " + " | ".join(map(format_cell, row)) + " |"
        for row in rows
    )

    return "\n".join(lines)


def frame_table(frame: pd.DataFrame) -> str:
    return markdown_table(
        frame.columns,
        frame.itertuples(index=False, name=None),
    )


def load_raw() -> pd.DataFrame:
    raw = read_orders(DATA / "orders.csv")

    assert tuple(raw.columns) == ORDER_COLUMNS
    assert len(raw) == 12400
    assert raw["order_id"].nunique() == 12000
    assert int(raw.duplicated().sum()) == 400

    return raw


def split_orders(cleaned: pd.DataFrame):
    train, test = train_test_split(
        cleaned,
        test_size=0.2,
        random_state=SEED,
        stratify=cleaned["cancelled"],
    )

    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    train_ids = set(train["order_id"])
    test_ids = set(test["order_id"])

    assert train_ids.isdisjoint(test_ids)
    assert train_ids | test_ids == set(cleaned["order_id"])
    assert len(train) + len(test) == len(cleaned)
    assert set(train["cancelled"].unique()) == {0, 1}
    assert set(test["cancelled"].unique()) == {0, 1}

    return train, test


def data_quality_table(raw: pd.DataFrame) -> str:
    distinct = raw.drop_duplicates().reset_index(drop=True)

    zero_items = distinct["items"].eq(0)
    negative_distance = distinct["distance_km"].lt(0).fillna(False)
    accuracy = zero_items | negative_distance

    missing = distinct.loc[:, list(MISSING_COLUMNS)].isna()
    encoded_weather = distinct["weather"].eq("NA").fillna(False)
    incomplete = missing.any(axis=1) | encoded_weather

    city = distinct["city"].astype("string")
    city_defect = city.ne(standardise_city(city)).fillna(False)

    timestamps = distinct["order_ts"].astype("string")
    day_first = timestamps.str.fullmatch(
        r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}",
        na=False,
    )

    currency_text = (
        distinct["order_value_inr"]
        .astype("string")
        .str.contains(r"^INR\s*", regex=True, na=False)
    )

    inconsistent = city_defect | day_first | currency_text

    parsed = parse_order_timestamp(timestamps)
    future = parsed.gt(pd.Timestamp.now(tz="UTC").tz_localize(None))
    untimely = ~parsed.between(START_DATE, END_DATE) | future

    rows = [
        (
            "Accuracy",
            f"Zero items: {int(zero_items.sum())}; "
            f"negative distance: {int(negative_distance.sum())}",
            int(accuracy.sum()),
            "Cleaning step 4",
        ),
        (
            "Completeness",
            f"Missing cells: {int(missing.sum().sum())}; "
            f"weather NA: {int(encoded_weather.sum())}",
            int(incomplete.sum()),
            "Cleaning step 2; training-only imputation",
        ),
        (
            "Consistency",
            f"Day-first dates: {int(day_first.sum())}; "
            f"city variants: {int(city_defect.sum())}; "
            f"currency text: {int(currency_text.sum())}",
            int(inconsistent.sum()),
            "Cleaning steps 2 and 3",
        ),
        (
            "Timeliness",
            "Timestamps outside the specified window or in the future",
            int(untimely.sum()),
            "Cleaning step 3; post-cleaning assertions",
        ),
    ]

    return markdown_table(
        ("Dimension", "Observed defect", "Affected distinct rows", "Treatment"),
        rows,
    )


def merge_training(train: pd.DataFrame) -> pd.DataFrame:
    restaurants = pd.read_csv(DATA / "restaurants.csv")
    customers = pd.read_csv(DATA / "customers.csv").drop(columns="city")

    assert restaurants["restaurant_id"].is_unique
    assert customers["customer_id"].is_unique

    merged = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
        indicator="_merge_restaurant",
    )

    merged = merged.merge(
        customers,
        on="customer_id",
        how="left",
        validate="many_to_one",
        indicator="_merge_customer",
    )

    assert merged["_merge_restaurant"].eq("both").all()
    assert merged["_merge_customer"].eq("both").all()
    assert len(merged) == len(train)

    return merged


def business_aggregations(merged: pd.DataFrame):
    index = pd.MultiIndex.from_product(
        [CITIES, WEATHER],
        names=["city", "weather"],
    )

    grouped = (
        merged.groupby(["city", "weather"], observed=True)
        .agg(
            mean_delivery_min=(TARGET, "mean"),
            order_count=("order_id", "size"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reindex(index)
    )

    assert grouped.notna().all().all()

    grouped["cancellation_rate"] *= 100

    late = (
        merged.assign(late=merged[TARGET].gt(60))
        .groupby("city", observed=True)["late"]
        .mean()
        .reindex(CITIES)
        .mul(100)
        .rename("orders_above_60_pct")
    )

    return grouped, late


def verify_numpy(
    train: pd.DataFrame,
    grouped: pd.DataFrame,
    late: pd.Series,
):
    delivery = train[TARGET].to_numpy(dtype=float)
    city = train["city"].to_numpy(dtype=str)
    weather = train["weather"].to_numpy(dtype=str)

    city_masks = city[:, None] == np.asarray(CITIES)[None, :]
    weather_masks = weather[:, None] == np.asarray(WEATHER)[None, :]

    city_counts = city_masks.sum(axis=0)
    assert np.all(city_counts > 0)

    late_pct = (
        (city_masks & (delivery[:, None] > 60)).sum(axis=0)
        / city_counts
        * 100.0
    )

    combined = city_masks[:, :, None] & weather_masks[:, None, :]

    counts = combined.sum(axis=0)
    assert np.all(counts > 0)

    totals = np.einsum(
        "n,ncw->cw",
        delivery,
        combined,
    )

    mean_matrix = totals / counts

    pandas_matrix = (
        grouped["mean_delivery_min"]
        .unstack("weather")
        .reindex(index=CITIES, columns=WEATHER)
        .to_numpy(dtype=float)
    )

    late_difference = float(
        np.max(np.abs(late_pct - late.to_numpy(dtype=float)))
    )

    mean_difference = float(
        np.max(np.abs(mean_matrix - pandas_matrix))
    )

    np.testing.assert_allclose(
        late_pct,
        late.to_numpy(dtype=float),
        rtol=0,
        atol=1e-6,
    )

    np.testing.assert_allclose(
        mean_matrix,
        pandas_matrix,
        rtol=0,
        atol=1e-6,
    )

    matrix = pd.DataFrame(
        mean_matrix,
        index=pd.Index(CITIES, name="city"),
        columns=WEATHER,
    )

    return matrix, late_difference, mean_difference


def exploratory_statistics(train: pd.DataFrame):
    skewness = []

    for column in (TARGET, "order_value_inr"):
        values = train[column].to_numpy(dtype=float)

        assert np.all(values > 0)

        skewness.append((
            column,
            float(stats.skew(values, bias=False)),
            float(stats.skew(np.log1p(values), bias=False)),
        ))

    candidates = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
        "is_value_outlier",
    ]

    correlations = (
        train.loc[:, [TARGET, *candidates]]
        .corr(method="pearson")[TARGET]
        .drop(TARGET)
        .dropna()
    )

    top_features = correlations.abs().nlargest(3).index

    strongest = [
        (column, float(correlations.loc[column]))
        for column in top_features
    ]

    return skewness, strongest


def hypothesis_tests(train: pd.DataFrame):
    clear = train.loc[train["weather"].eq("clear"), TARGET]
    rain = train.loc[train["weather"].eq("rain"), TARGET]

    assert len(clear) >= 500
    assert len(rain) >= 500

    clear_sample = clear.sample(n=500, random_state=SEED)
    rain_sample = rain.sample(n=500, random_state=SEED)

    clear_normality = stats.shapiro(clear_sample)
    rain_normality = stats.shapiro(rain_sample)

    normality_rows = []

    for label, result in (
        ("clear", clear_normality),
        ("rain", rain_normality),
    ):
        normality_rows.append((
            label,
            500,
            "Sample population is normally distributed",
            "Sample population is not normally distributed",
            float(result.statistic),
            float(result.pvalue),
            ALPHA,
            "Reject H0" if result.pvalue < ALPHA else "Fail to reject H0",
        ))

    normal = (
        clear_normality.pvalue >= ALPHA
        and rain_normality.pvalue >= ALPHA
    )

    if normal:
        comparison = stats.ttest_ind(
            clear,
            rain,
            equal_var=False,
            alternative="two-sided",
        )
        comparison_name = "Welch independent t-test"
        comparison_h0 = "Clear and rain have equal mean delivery times"
        comparison_h1 = "Mean delivery times differ"
        comparison_scope = "mean delivery times"
    else:
        comparison = stats.mannwhitneyu(
            clear,
            rain,
            alternative="two-sided",
            method="asymptotic",
        )
        comparison_name = "Mann-Whitney U"
        comparison_h0 = "Clear and rain have the same delivery-time distribution"
        comparison_h1 = "The delivery-time distributions differ"
        comparison_scope = "delivery-time distributions"

    comparison_decision = (
        f"Reject H0: weather groups differ in {comparison_scope}."
        if comparison.pvalue < ALPHA
        else f"Fail to reject H0: insufficient evidence of a difference in {comparison_scope}."
    )

    city_groups = [
        train.loc[train["city"].eq(city), TARGET].to_numpy(dtype=float)
        for city in CITIES
    ]

    if normal:
        city_result = stats.f_oneway(*city_groups)
        city_name = "One-way ANOVA"
        city_h0 = "All five cities have equal mean delivery times"
        city_h1 = "At least one city has a different mean"
        city_scope = "mean delivery time"
    else:
        city_result = stats.kruskal(*city_groups)
        city_name = "Kruskal-Wallis"
        city_h0 = "The five cities have the same delivery-time distribution"
        city_h1 = "At least one city has a different distribution"
        city_scope = "delivery-time distributions"

    city_decision = (
        f"Reject H0: investigate differences in {city_scope} across cities."
        if city_result.pvalue < ALPHA
        else f"Fail to reject H0: insufficient evidence of city differences in {city_scope}."
    )

    observed = (
        pd.crosstab(train["payment_mode"], train["cancelled"])
        .reindex(columns=[0, 1], fill_value=0)
    )

    assert (observed.sum(axis=0) > 0).all()
    assert (observed.sum(axis=1) > 0).all()

    chi2, chi_p, degrees, expected_values = stats.chi2_contingency(
        observed.to_numpy(),
        correction=False,
    )

    expected = pd.DataFrame(
        expected_values,
        index=observed.index,
        columns=observed.columns,
    )

    assert np.all(expected_values >= 5)

    chi_decision = (
        "Reject H0: cancellation is statistically associated with payment mode."
        if chi_p < ALPHA
        else "Fail to reject H0: insufficient evidence of payment-mode association."
    )

    delivery = train[TARGET].to_numpy(dtype=float)

    sample_size = len(delivery)
    mean = float(np.mean(delivery))
    std = float(np.std(delivery, ddof=1))
    standard_error = std / np.sqrt(sample_size)

    interval = (
        mean - 1.96 * standard_error,
        mean + 1.96 * standard_error,
    )

    test_rows = [
        (
            comparison_name,
            comparison_h0,
            comparison_h1,
            float(comparison.statistic),
            float(comparison.pvalue),
            ALPHA,
            comparison_decision,
        ),
        (
            city_name,
            city_h0,
            city_h1,
            float(city_result.statistic),
            float(city_result.pvalue),
            ALPHA,
            city_decision,
        ),
        (
            "Chi-square independence",
            "Payment mode and cancellation are independent",
            "Payment mode and cancellation are associated",
            float(chi2),
            float(chi_p),
            ALPHA,
            chi_decision,
        ),
    ]

    return {
        "normality": normality_rows,
        "normal": normal,
        "tests": test_rows,
        "observed": observed,
        "expected": expected,
        "chi_degrees": int(degrees),
        "clear_count": len(clear),
        "rain_count": len(rain),
        "clear_mean": float(clear.mean()),
        "rain_mean": float(rain.mean()),
        "sample_size": sample_size,
        "mean": mean,
        "std": std,
        "standard_error": float(standard_error),
        "interval": interval,
    }


def write_report(
    raw,
    cleaned,
    audit,
    train,
    test,
    imputation,
    lower,
    upper,
    grouped,
    late,
    matrix,
    late_difference,
    mean_difference,
    skewness,
    correlations,
    hypotheses,
    manifest,
):
    normality_explanation = (
        "Neither Shapiro-Wilk test rejects normality at 0.05. "
        "The prescribed parametric comparisons are therefore used. "
        "Welch's test does not assume equal group variances."
        if hypotheses["normal"]
        else
        "At least one Shapiro-Wilk test rejects normality at 0.05. "
        "The prescribed non-parametric comparisons are therefore used. "
        "These tests assess distributions or rank differences rather "
        "than directly establishing a difference in arithmetic means."
    )

    test_headers = (
        "Test", "H0", "H1", "Statistic",
        "p-value", "Alpha", "Business decision",
    )

    ci_lower, ci_upper = hypotheses["interval"]

    strongest_feature, strongest_correlation = correlations[0]

    sections = [
        "# Part A — Data foundation and statistical audit",
        "## 1. Scope and provenance",
        (
            "The analysis uses synthetic food-delivery orders generated "
            "by the unchanged instructor-provided script with seed 2026. "
            "The data partition uses random seed 42. "
            "Raw source files are preserved."
        ),
        (
            "The four cleaning steps precede stratified partitioning. "
            "All estimated preprocessing parameters, exploratory statistics "
            "and inferential tests use training data only. The test set is "
            "retained for downstream model evaluation."
        ),
        "## 2. Cleaning and transformation audit",
        markdown_table(
            ("Stage", "Rows", "Missing cells in four specified columns"),
            audit,
        ),
        (
            f"The original file contains {len(raw):,} rows. "
            f"Cleaning retains {len(cleaned):,} valid orders. "
            "Extreme but possible basket sizes and order values remain "
            "available for anomaly detection."
        ),
        (
            "All post-cleaning assertions passed: duplicate removal, "
            "unique identifiers, valid cities, positive item counts and "
            "distances, valid timestamps and numeric basket values."
        ),
        "## 3. Data quality dimensions",
        data_quality_table(raw),
        (
            "Affected-row counts refer to deduplicated raw orders; "
            "individual defect counts can overlap. Exact duplicates are "
            "reported separately in the cleaning log."
        ),
        "## 4. Partitioning and leakage prevention",
        markdown_table(
            ("Partition", "Rows", "Value outliers"),
            [
                ("Training", len(train), int(train["is_value_outlier"].sum())),
                ("Test", len(test), int(test["is_value_outlier"].sum())),
            ],
        ),
        (
            "The 80/20 split is stratified on cancelled with seed 42. "
            "Order identifiers are disjoint between partitions. "
            "The test partition is not used to estimate transformations."
        ),
        "### Training-derived outlier fences",
        markdown_table(
            ("Parameter", "Value"),
            [
                ("Q1 minus 1.5 IQR", lower),
                ("Q3 plus 1.5 IQR", upper),
            ],
        ),
        (
            "Outliers are flagged, not removed or capped. "
            "Both partitions use identical training-derived fences."
        ),
        "### Training-derived imputation values",
        markdown_table(
            ("Column", "Strategy", "Fitted value"),
            [
                (
                    column,
                    "Mode" if column == "weather" else "Median",
                    value,
                )
                for column, value in imputation.items()
            ],
        ),
        (
            "The original partition files retain missing values. "
            "Separate imputed partitions contain no missing values. "
            "Part B must fit its own imputers inside cross-validation."
        ),
        "## 5. Relational integrity and business aggregation",
        (
            "Restaurant and customer joins use left joins with "
            "many-to-one validation and distinct indicators. Both join "
            "indicators contain zero unmatched records. The customer "
            "city column is omitted to preserve the order city."
        ),
        "### City and weather performance",
        frame_table(
            grouped.reset_index().rename(
                columns={"cancellation_rate": "cancellation_rate_pct"}
            )
        ),
        "### Orders exceeding 60 minutes",
        frame_table(late.reset_index()),
        "## 6. Independent NumPy verification",
        frame_table(matrix.reset_index()),
        markdown_table(
            ("Calculation", "Maximum absolute difference", "Tolerance"),
            [
                ("Late-delivery percentages", late_difference, 1e-6),
                ("City-weather mean matrix", mean_difference, 1e-6),
            ],
        ),
        (
            "Both calculations agree with pandas within the required "
            "tolerance. Boolean broadcasting and axis reductions are "
            "used without loops over individual orders."
        ),
        "## 7. Exploratory statistical analysis",
        "### Skewness before and after log transformation",
        markdown_table(
            ("Variable", "Original skewness", "log1p skewness"),
            skewness,
        ),
        (
            "The natural log of one plus the variable is used for "
            "descriptive comparison only. Neither the ETA target nor "
            "basket value is replaced in the saved datasets."
        ),
        "### Strongest numerical feature correlations with ETA",
        markdown_table(
            ("Feature", "Pearson correlation"),
            correlations,
        ),
        (
            f"Among the selected numeric features, {strongest_feature} "
            f"has the strongest absolute correlation with delivery time "
            f"(r = {strongest_correlation:.4f}). This describes linear "
            "association and is not evidence of causation."
        ),
        (
            "Identifiers, cancellation outcomes and refund indicators "
            "are excluded from the correlation candidates. Correlations "
            "are calculated on the imputed training partition."
        ),
        "## 8. Statistical hypothesis testing",
        "### 8.1 Normality assessment",
        markdown_table(
            ("Weather", "Sample size", "H0", "H1", "W", "p-value",
             "Alpha", "Decision"),
            hypotheses["normality"],
        ),
        normality_explanation,
        "### 8.2 Weather, city and payment-mode comparisons",
        markdown_table(test_headers, hypotheses["tests"]),
        markdown_table(
            ("Weather", "Training orders", "Mean delivery minutes"),
            [
                (
                    "clear",
                    hypotheses["clear_count"],
                    hypotheses["clear_mean"],
                ),
                (
                    "rain",
                    hypotheses["rain_count"],
                    hypotheses["rain_mean"],
                ),
            ],
        ),
        (
            "The city test follows the assessment's prescribed choice "
            "based on the weather normality assessment. This does not "
            "independently establish normality within every city."
        ),
        "### 8.3 Payment-mode independence contingency tables",
        "Observed frequencies:",
        frame_table(hypotheses["observed"].reset_index()),
        "Expected frequencies under independence:",
        frame_table(hypotheses["expected"].reset_index()),
        (
            f"Degrees of freedom: {hypotheses['chi_degrees']}. "
            "All expected frequencies are at least five."
        ),
        (
            "A significant association does not establish that payment "
            "mode causes cancellation. Other variables and the synthetic "
            "data-generating process can influence the relationship."
        ),
        "### 8.4 Confidence interval for mean delivery time",
        markdown_table(
            ("Parameter", "Value"),
            [
                ("Training sample size", hypotheses["sample_size"]),
                ("Sample mean", hypotheses["mean"]),
                ("Sample standard deviation", hypotheses["std"]),
                ("Standard error", hypotheses["standard_error"]),
                ("Confidence level", "95%"),
                ("Lower bound", ci_lower),
                ("Upper bound", ci_upper),
            ],
        ),
        (
            "The interval is calculated as x-bar ± 1.96 × s / sqrt(n). "
            "Under the sampling assumptions, approximately 95 percent "
            "of intervals constructed by this procedure over repeated "
            "samples would contain the population mean."
        ),
        (
            "A confidence interval is an estimation procedure rather "
            "than a separate hypothesis test; an H0, H1, test statistic "
            "and p-value are therefore not applicable to this calculation."
        ),
        (
            "Type I error: concluding that clear and rainy weather "
            "differ in the tested delivery-time characteristic when "
            "no such difference exists."
        ),
        (
            "Type II error: failing to detect a real difference "
            "between clear and rainy weather."
        ),
        "## 9. Source integrity and reproducibility",
        "    PYTHONPATH=. python scripts/partA_clean_and_audit.py",
        markdown_table(
            ("Raw artifact", "SHA-256"),
            manifest.items(),
        ),
        (
            "Raw source checksums remain unchanged. The resulting "
            "partitions are reproducible using the pinned environment "
            "and seed 42."
        ),
        "## 10. Limitations",
        (
            "The results describe a synthetic dataset and must not be "
            "interpreted as evidence about actual food-delivery operations. "
            "Repeated customers and restaurants may limit independent "
            "sampling assumptions. The hypothesis tests are exploratory "
            "and use the individually prescribed significance level."
        ),
        (
            "Model selection, business-cost thresholds and production "
            "release decisions remain outside the scope of Part A."
        ),
    ]

    REPORT.write_text(
        "\n\n".join(sections) + "\n",
        encoding="utf-8",
    )


def save_partitions(partitions: dict) -> None:
    for filename, frame in partitions.items():
        path = DATA / filename

        frame.to_csv(
            path,
            index=False,
            date_format="%Y-%m-%d %H:%M",
            lineterminator="\n",
        )

        restored = read_orders(path)

        assert len(restored) == len(frame)
        assert restored["order_id"].tolist() == frame["order_id"].tolist()
        assert missing_count(restored) == missing_count(frame)

        if filename.endswith("_imputed.csv"):
            assert not restored.isna().any().any()


def main():
    manifest = source_manifest()
    raw = load_raw()

    audit = []
    cleaned = clean_orders(raw, audit=audit)
    assert_clean_orders(cleaned)

    distinct = raw.drop_duplicates()
    invalid = (
        distinct["items"].eq(0)
        | distinct["distance_km"].lt(0).fillna(False)
    )

    assert len(cleaned) == len(distinct) - int(invalid.sum())

    train, test = split_orders(cleaned)

    audit.extend([
        ("Training partition", len(train), missing_count(train)),
        ("Test partition", len(test), missing_count(test)),
    ])

    train, test, lower, upper = flag_outliers(train, test)

    audit.extend([
        ("Training after outlier flag", len(train), missing_count(train)),
        ("Test after outlier flag", len(test), missing_count(test)),
    ])

    train_imputed, test_imputed, values = impute_train_test(
        train, test
    )

    audit.extend([
        (
            "Training after imputation",
            len(train_imputed),
            missing_count(train_imputed),
        ),
        (
            "Test after imputation",
            len(test_imputed),
            missing_count(test_imputed),
        ),
    ])

    merged = merge_training(train_imputed)
    grouped, late = business_aggregations(merged)

    matrix, late_difference, mean_difference = verify_numpy(
        train_imputed,
        grouped,
        late,
    )

    skewness, correlations = exploratory_statistics(train_imputed)
    hypotheses = hypothesis_tests(train_imputed)

    assert source_manifest() == manifest

    save_partitions({
        "train.csv": train,
        "test.csv": test,
        "train_imputed.csv": train_imputed,
        "test_imputed.csv": test_imputed,
    })

    write_report(
        raw,
        cleaned,
        audit,
        train,
        test,
        values,
        lower,
        upper,
        grouped,
        late,
        matrix,
        late_difference,
        mean_difference,
        skewness,
        correlations,
        hypotheses,
        manifest,
    )

    assert source_manifest() == manifest

    print("Part A: cleaning and statistical audit")

    for stage, count, missing in audit:
        print(f"{stage}: rows={count}, missing_cells={missing}")

    print(f"Cleaned orders: {len(cleaned)}")
    print(f"Training orders: {len(train)}")
    print(f"Test orders: {len(test)}")
    print(f"Outlier fences: {lower:.6f}, {upper:.6f}")
    print(f"Training outliers: {train['is_value_outlier'].sum()}")
    print(f"Test outliers: {test['is_value_outlier'].sum()}")
    print(f"Training-derived imputation: {values}")
    print("Restaurant merge unmatched rows: 0")
    print("Customer merge unmatched rows: 0")
    print(f"NumPy late-delivery maximum difference: {late_difference:.12g}")
    print(f"NumPy city-weather maximum difference: {mean_difference:.12g}")

    for column, before, after in skewness:
        print(f"Skewness {column}: original={before:.8g}, log1p={after:.8g}")

    for column, coefficient in correlations:
        print(f"Correlation {column}: {coefficient:.8g}")

    for row in hypotheses["normality"]:
        print(
            f"Shapiro-Wilk {row[0]}: "
            f"W={row[4]:.8g}, p={row[5]:.8g}"
        )

    for row in hypotheses["tests"]:
        print(
            f"{row[0]}: statistic={row[3]:.8g}, "
            f"p={row[4]:.8g}"
        )

    ci_lower, ci_upper = hypotheses["interval"]
    print(f"Mean ETA 95% CI: [{ci_lower:.6f}, {ci_upper:.6f}]")
    print("Raw source integrity: passed")
    print(f"Report: {REPORT.relative_to(ROOT)}")
    print("Part A acceptance assertions passed")


if __name__ == "__main__":
    main()
