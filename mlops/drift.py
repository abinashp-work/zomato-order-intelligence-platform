"""Reference-quantile PSI and two-sample distribution comparisons."""

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp

SEED = 42

NUMERIC_INPUTS = (
    "items", "order_value_inr", "distance_km",
    "prep_time_min", "rider_load", "promo_used",
)

WEATHER = ("clear", "rain", "heavy_rain", "missing")


def stability_index(reference_counts, candidate_counts):
    p = np.array(reference_counts, dtype=float, copy=True)
    q = np.array(candidate_counts, dtype=float, copy=True)

    if p.sum() <= 0 or q.sum() <= 0:
        raise ValueError("PSI requires non-empty distributions")

    p /= p.sum()
    q /= q.sum()

    p[p == 0] = 1e-4
    q[q == 0] = 1e-4

    p /= p.sum()
    q /= q.sum()

    return float(np.sum((q - p) * np.log(q / p)))


def numeric_psi(reference, candidate):
    a = pd.Series(reference).dropna().to_numpy(dtype=float)
    b = pd.Series(candidate).dropna().to_numpy(dtype=float)

    edges = np.unique(np.quantile(a, np.linspace(0, 1, 11)))

    if len(edges) <= 2:
        edges = np.array([-np.inf, np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf

    p = np.histogram(a, bins=edges)[0]
    q = np.histogram(b, bins=edges)[0]

    return stability_index(p, q), len(edges) - 1


def weather_counts(frame):
    values = frame.weather.fillna("missing")
    unexpected = set(values.unique()) - set(WEATHER)

    if unexpected:
        raise ValueError(f"Unexpected weather categories: {unexpected}")

    return values.value_counts().reindex(WEATHER, fill_value=0)


def classification(value):
    if value > 0.2:
        return "significant drift"
    if value >= 0.1:
        return "monitor"
    return "no drift"


def shifted_copy(test):
    shifted = test.copy(deep=True)
    shifted["distance_km"] += 4

    target = round(len(shifted) * 0.25)
    current = int(shifted.weather.eq("heavy_rain").sum())

    eligible = shifted.index[~shifted.weather.eq("heavy_rain").fillna(False)]
    chosen = np.random.default_rng(SEED).choice(
        eligible.to_numpy(),
        size=target - current,
        replace=False,
    )

    shifted.loc[chosen, "weather"] = "heavy_rain"

    assert shifted.weather.eq("heavy_rain").sum() == target

    return shifted, current, target


def evaluate(train, test):
    shifted, original_rain, target_rain = shifted_copy(test)
    rows = []

    for name, candidate in (
        ("Original test", test),
        ("Shifted test", shifted),
    ):
        for column in NUMERIC_INPUTS:
            value, bins = numeric_psi(train[column], candidate[column])

            ks = ks_2samp(
                train[column].dropna(),
                candidate[column].dropna(),
            )

            rows.append((
                name, column, bins,
                float(ks.statistic),
                float(ks.pvalue),
                value,
                classification(value),
            ))

        value = stability_index(
            weather_counts(train),
            weather_counts(candidate),
        )

        rows.append((
            name, "weather", len(WEATHER),
            None, None, value, classification(value),
        ))

    assert len(rows) == 14
    assert all(row[5] <= 0.2 for row in rows if row[0] == "Original test")
    assert any(
        row[0] == "Shifted test"
        and row[1] == "distance_km"
        and row[5] > 0.2
        for row in rows
    )

    return rows, original_rain, target_rain
