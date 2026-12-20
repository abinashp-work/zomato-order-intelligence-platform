"""Group evaluation, data classification and cost-sensitive oversight."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from mlops.pipeline_gates import threshold

ROOT = Path(__file__).resolve().parents[1]


def divide(a, b):
    return float(a / b) if b else None


def fairness(test, eta, flags):
    frame = test.copy()
    frame["eta_prediction"] = eta
    frame["flag"] = flags
    rows = []

    for city, group in frame.groupby("city", sort=True):
        y = group.cancelled.to_numpy()
        p = group.flag.to_numpy()

        tp = int(np.sum((y == 1) & (p == 1)))
        fp = int(np.sum((y == 0) & (p == 1)))
        positives = int(np.sum(y == 1))
        negatives = int(np.sum(y == 0))

        residual = group.eta_prediction - group.delivery_time_min

        rows.append((
            city, len(group), positives,
            divide(tp + fp, len(group)),
            divide(tp, positives),
            divide(fp, negatives),
            divide(tp, tp + fp),
            float(np.mean(np.abs(residual))),
            float(np.sqrt(np.mean(residual ** 2))),
        ))

    assert len(rows) == 5

    selection = [r[3] for r in rows]
    tpr = [r[4] for r in rows if r[4] is not None]
    ratio = divide(min(selection), max(selection))

    measures = {
        "demographic_parity_difference": max(selection) - min(selection),
        "equal_opportunity_difference": max(tpr) - min(tpr),
        "minimum_to_maximum_selection_ratio": ratio,
        "selection_ratio_review": ratio is not None and bool(ratio < 0.8),
    }

    return rows, measures


@lru_cache(maxsize=1)
def policy_thresholds():
    report = (ROOT / "reports/partB_cancel_risk.md").read_text()
    sweep = report.split("### Full training OOF threshold sweep", 1)[1]
    sweep = sweep.split("\n### ", 1)[0]

    rows = []

    for line in sweep.splitlines():
        if not line.startswith("|"):
            continue

        values = [v.strip() for v in line.strip("|").split("|")]

        if len(values) != 6:
            continue

        try:
            rows.append(tuple(map(float, values)))
        except ValueError:
            continue

    assert len(rows) == 91

    low = threshold()

    # Calls require higher precision than routine confirmation messages.
    # This is an operational policy assumption, not a calibrated outcome model.
    eligible = [r for r in rows if r[0] > low and r[1] >= 0.30]
    assert eligible

    high = min(eligible, key=lambda r: (r[5], r[0]))[0]

    return low, high


def oversight_band(score):
    low, high = policy_thresholds()

    if score < low:
        return "no_action"
    if score < high:
        return "confirmation_message"
    return "human_support_call"


def oversight(test, risk):
    low, high = policy_thresholds()

    definitions = (
        ("No action", risk < low, "No intervention"),
        (
            "Proactive confirmation",
            (risk >= low) & (risk < high),
            "Message and confirmation costs require measurement",
        ),
        (
            "Human support call",
            risk >= high,
            "Staff time and customer impact require measurement",
        ),
    )

    rows = []

    for action, mask, consequence in definitions:
        count = int(mask.sum())
        positives = int(test.loc[mask, "cancelled"].sum())

        rows.append((
            action, count, positives,
            1000 * count / len(test),
            consequence,
        ))

    assert sum(row[1] for row in rows) == len(test)

    return rows, low, high


def privacy():
    files = (
        "restaurants.csv", "customers.csv", "orders.csv",
        "anomaly_truth.csv", "interactions.csv", "tickets.csv",
        "help_center.json", "golden_set.json",
    )

    direct = {
        "customer_id", "user_id", "order_id",
        "ticket_id", "restaurant_id",
    }

    quasi = {
        "city", "order_ts", "text", "question",
        "monthly_orders", "avg_order_value_inr",
        "promo_share", "late_night_share",
        "distance_km", "payment_mode",
        "order_value_inr",
    }

    rows = []

    for name in files:
        path = ROOT / "data" / name

        if path.suffix == ".csv":
            fields = list(pd.read_csv(path, nrows=0).columns)
        else:
            content = json.loads(path.read_text())

            if isinstance(content, list):
                fields = sorted({
                    key
                    for record in content
                    for key in record
                })
            else:
                fields = sorted(content)

        for field in fields:
            if field in direct:
                category = "Direct identifier"
                reason = "Entity-level identifier; omit from logs"
            elif field in quasi:
                category = "Quasi-identifier"
                reason = "May reveal identity or behaviour in combination"
            else:
                category = "Non-identifying"
                reason = "Synthetic attribute or operational information"

            rows.append((name, field, category, reason))

    return rows
