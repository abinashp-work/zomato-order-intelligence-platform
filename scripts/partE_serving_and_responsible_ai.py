"""Reproduce release, monitoring, drift and responsible-AI evidence."""

import json
import os
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from fastapi.testclient import TestClient

from app.main import app, OrderRequest
from mlops.pipeline_gates import evaluate, partitions
from mlops.drift import evaluate as evaluate_drift, weather_counts
from mlops.governance import fairness, oversight, privacy
from mlops.monitoring import Monitor

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def table(headers, rows):
    def cell(value):
        if value is None:
            return "N/A"
        if isinstance(value, (float, np.floating)):
            return f"{value:.6f}"
        return str(value).replace("|", "\\|")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    lines.extend(
        "| " + " | ".join(map(cell, row)) + " |"
        for row in rows
    )

    return "\n".join(lines)


def store(path, value):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.strip() + "\n", encoding="utf-8")


def gate_execution():
    records = []

    for arguments, expected in (
        ([], 0),
        (["--deliberate-failure"], 1),
    ):
        command = [
            sys.executable, "-m", "mlops.pipeline_gates", *arguments
        ]

        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

        output = result.stdout + result.stderr

        print(output, end="")
        print("Exit status:", result.returncode)

        assert result.returncode == expected

        records.append(
            " ".join(["$ PYTHONPATH=. python -m mlops.pipeline_gates", *arguments])
            + "\n"
            + output
            + f"Exit status: {result.returncode}"
        )

    return "\n\n".join(records)


def benchmark(test, directory):
    path = directory / "predictions.jsonl"

    complete = test.dropna(subset=list(OrderRequest.model_fields))
    sample = complete.sample(n=100, random_state=SEED)

    measurements = {
        "/predict/eta": [],
        "/predict/cancel-risk": [],
    }

    import time

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}

        app.state.service.monitor = Monitor(path)

        for _, row in sample.iterrows():
            payload = OrderRequest.model_validate({
                field: row[field]
                for field in OrderRequest.model_fields
            }).model_dump(mode="json")

            for endpoint in measurements:
                started = time.perf_counter_ns()
                response = client.post(endpoint, json=payload)
                elapsed = (time.perf_counter_ns() - started) / 1_000_000

                assert response.status_code == 200, response.text

                measurements[endpoint].append(elapsed)

        metrics = app.state.service.monitor.snapshot()

    records = [
        json.loads(line)
        for line in path.read_text().splitlines()
    ]

    assert len(records) == 200
    assert metrics["total_predictions"] == 200
    assert metrics["total_errors"] == 0
    assert metrics["rolling_flag_count"] == 100

    required = {
        "timestamp", "model_version", "endpoint",
        "prediction", "confidence", "latency_ms", "status",
    }

    for record in records:
        assert set(record) == required
        assert record["model_version"]
        assert 0 <= record["confidence"] <= 1
        assert record["latency_ms"] >= 0
        assert record["status"] == 200

    combined = []
    rows = []

    for endpoint, values in measurements.items():
        combined.extend(values)

        p50, p95, p99 = np.percentile(values, [50, 95, 99])
        rows.append((endpoint, len(values), p50, p95, p99))

    rows.append(("Combined", 200, *np.percentile(combined, [50, 95, 99])))

    return metrics, rows, records[:20]


def write_cards(train, test, metrics, groups):
    common = (
        f"Training: {len(train):,} orders; test: {len(test):,} orders.\n\n"
        "Instructor-provided synthetic data. Fixed stratified split, seed 42."
    )

    eta_groups = table(
        ["City", "Orders", "Actual cancellations", "MAE", "RMSE"],
        [(r[0], r[1], r[2], r[7], r[8]) for r in groups],
    )

    cancel_groups = table(
        ["City", "Orders", "Positives", "Selection", "TPR", "FPR", "Precision"],
        [r[:7] for r in groups],
    )

    store(
        "docs/model_card_eta.md",
        "# Model card — Delivery-time estimation\n\n"
        "## Intended use\n\n"
        "Estimate delivery minutes at order time. Do not treat the estimate "
        "as a guaranteed delivery promise.\n\n"
        "## Training data\n\n" + common + "\n\n"
        "## Overall evaluation\n\n"
        + table(
            ["Metric", "Value"],
            [(k, v) for k, v in metrics.items() if k.startswith(("eta_", "baseline_"))],
        )
        + "\n\n## City-level evaluation\n\n" + eta_groups
        + "\n\n## Limitations and ethical considerations\n\n"
        "Synthetic data, missing input values and distribution shift limit "
        "transfer to real deliveries. Monitor systematic city-level errors. "
        "Do not penalise customers, restaurants or delivery partners using "
        "this estimate alone. Validate prospectively before deployment."
    )

    store(
        "docs/model_card_cancel_risk.md",
        "# Model card — Cancellation risk\n\n"
        "## Intended use\n\n"
        "Prioritise customer confirmation or human assistance. Never "
        "automatically cancel or restrict an order using this score.\n\n"
        "## Training data\n\n" + common + "\n\n"
        "## Overall evaluation\n\n"
        + table(
            ["Metric", "Value"],
            [(k, v) for k, v in metrics.items() if k.startswith("cancel_")],
        )
        + "\n\n## City-level evaluation\n\n" + cancel_groups
        + "\n\n## Limitations and ethical considerations\n\n"
        "The score is not a calibrated customer-outcome probability. "
        "Group statistics are uncertain because cancellations are rare. "
        "Inspect disparate interventions, preserve human review and measure "
        "operational costs before using the model for real customers."
    )


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    directory = ROOT / "logs/partE" / stamp
    directory.mkdir(parents=True)

    print("Release gate execution")
    gate_log = gate_execution()

    train, test = partitions()

    data, metrics, eta, risk, flags = evaluate()

    print("Statistical drift")
    drift, previous_rain, target_rain = evaluate_drift(train, test)

    print("Fairness and oversight")
    groups, disparities = fairness(test, eta, flags)
    bands, low, high = oversight(test, risk)

    print("200-request prediction benchmark")
    monitoring, latency, samples = benchmark(test, directory)

    privacy_rows = privacy()

    write_cards(train, test, metrics, groups)

    endpoints = [
        ("GET", "/", "Welcome"),
        ("GET", "/health", '{"status": "ok"}'),
        ("GET", "/info", "Model names, versions and features"),
        ("POST", "/predict/eta", "Delivery minutes and model version"),
        ("POST", "/predict/cancel-risk", "Probability, flag, threshold and version"),
        ("POST", "/support/ask", "Grounded answer and guardrail decisions"),
    ]

    report = [
        "# Part E — Serving and responsible AI",
        "## 1. API",
        table(["Method", "Endpoint", "Contract"], endpoints),
        "The trained pipelines call the original build_features transformer "
        "with frozen training frequencies. Recommendations and ticket triage "
        "remain additional service interfaces.",
        "Independent API assertions: `PYTHONPATH=. python tests/api_checks.py`.",
        "## 2. Packaging",
        "Pinned dependencies, CPU PyTorch, slim Python image and ignored "
        "runtime artifacts. Network and container evidence is recorded in "
        "docs/verification_log.md.",
        "## 3. Release gates",
        table(["Metric", "Value"], metrics.items()),
        "The data gate verifies the exact 20 engineered inputs, finite "
        "imputed values, binary target, non-constant features and minority "
        "share. The 5% minimum is configurable because naturally rarer "
        "events may require a lower threshold and different validation.",
        "The positive and deliberately failing executions are recorded in "
        "the verification log. No held-out data was used to retune the models.",
        "## 4. Monitoring",
        table(
            ["Endpoint", "Requests", "P50 ms", "P95 ms", "P99 ms"],
            latency,
        ),
        table(["Monitoring metric", "Value"], monitoring.items()),
        "The benchmark contains 200 sequential in-process TestClient "
        "prediction requests, not external network or production load. "
        "P99 captures slow requests that an average can hide.",
        "ETA confidence is an empirical validation RMSE-derived lower-bound "
        "proxy for the fraction of errors within ten minutes; it is not an "
        "individual confidence interval. Cancellation confidence is the "
        "uncalibrated score of the selected class.",
        "## 5. Distribution drift",
        table(
            ["Comparison", "Input", "Bins", "KS", "p-value", "PSI", "Status"],
            drift,
        ),
        f"Heavy-rain rows: {previous_rain} before shift, "
        f"{target_rain} after shift, out of {len(test)} rows.",
        "Reference data is the raw training partition. Missing numeric values "
        "are excluded. Duplicate quantile edges are removed. Empty-bin shares "
        "receive 1e-4 smoothing and are renormalised.",
        "Weather counts:",
        table(
            ["Category", "Training", "Original test"],
            [
                (key, int(weather_counts(train)[key]), int(weather_counts(test)[key]))
                for key in ("clear", "rain", "heavy_rain", "missing")
            ],
        ),
        "Investigate significant PSI above 0.2 and repeated monitoring-range "
        "changes before initiating retraining. Retrain only after validation "
        "on newly collected data and repeat every release gate.",
        "## 6. Responsible AI",
        "### City fairness",
        table(
            ["City", "Orders", "Positives", "Selection", "TPR", "FPR",
             "Precision", "ETA MAE", "ETA RMSE"],
            groups,
        ),
        table(["Measure", "Value"], disparities.items()),
        "A minimum-to-maximum selection ratio below 0.80 triggers review. "
        "Small positive counts make individual city estimates uncertain. "
        "A mitigation is to audit interventions and test recalibration on "
        "new validation data; improved parity may change detection and cost.",
        "### Privacy classification",
        table(["Generated file", "Field", "Classification", "Reason"], privacy_rows),
        "Pseudonymisation replaces identifiers with reversible or linkable "
        "surrogates. Anonymisation removes reasonable means of identifying "
        "individuals. Prediction logs store neither raw identifiers nor text.",
        "### Human oversight",
        f"Confirmation threshold: {low:.2f}. Human-call threshold: {high:.2f}.",
        table(
            ["Action", "Test orders", "Actual cancellations",
             "Orders per 1000", "Cost implication"],
            bands,
        ),
        "Both boundaries derive from the frozen Part B training OOF cost "
        "sweep. The higher boundary requires at least 30% OOF precision "
        "and selects the lowest recorded cost among eligible thresholds. "
        "The 30% rule is a documented operational assumption.",
        "The original loss assigns INR 120 to false negatives and INR 15 "
        "to false positives. Intervention efficacy and staff/message costs "
        "are not observed, so net intervention savings are not claimed.",
        "### Model documentation",
        "`docs/model_card_eta.md` and `docs/model_card_cancel_risk.md`.",
        "## 7. Reproduction",
        "`PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py`.",
    ]

    store(
        "reports/partE_serving_and_responsible_ai.md",
        "\n\n".join(report),
    )

    evidence = {
        "data": data,
        "metrics": metrics,
        "drift": drift,
        "fairness": groups,
        "disparities": disparities,
        "oversight": bands,
        "monitoring": monitoring,
        "latency": latency,
    }

    (directory / "acceptance.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n"
    )

    verification = (
        "## Part E exact assessment acceptance\n\n"
        "### Passing and deliberately failing release gates\n\n"
        "```text\n" + gate_log + "\n```\n\n"
        "### Prediction monitoring\n\n"
        + table(["Metric", "Value"], monitoring.items())
        + "\n\n"
        + table(["Endpoint", "Requests", "P50 ms", "P95 ms", "P99 ms"], latency)
        + "\n\n### Twenty actual prediction log records\n\n"
        "```json\n"
        + "\n".join(json.dumps(r, allow_nan=False) for r in samples)
        + "\n```\n"
    )

    (directory / "verification.md").write_text(verification)

    print("PART E EXACT ASSESSMENT ACCEPTANCE PASSED")
    print("Evidence:", directory)


if __name__ == "__main__":
    main()
