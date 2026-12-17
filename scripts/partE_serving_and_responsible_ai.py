"""Execute release gates and reproduce the Part E report."""

import json
import os
import runpy
import socket
import subprocess
import sys
import time

from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np

from mlops.quality import (
    partitions,
    release_gates,
    drift_report,
    fairness_report,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs/partE"

OUT.mkdir(parents=True, exist_ok=True)


def format_value(value):
    if value is None:
        return "N/A"

    if isinstance(value, (float, np.floating)):
        return f"{value:.6f}"

    return str(value).replace("|", "\\|")


def table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in rows:
        lines.append(
            "| " + " | ".join(
                format_value(value) for value in row
            ) + " |"
        )

    return "\n".join(lines)


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def start_server(port, run_directory, request_log):
    environment = dict(os.environ)

    environment.update({
        "ORDER_API_LOG": str(request_log),
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
    })

    output = (
        run_directory / "uvicorn.log"
    ).open("w", encoding="utf-8")

    started = time.perf_counter()

    process = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn",
            "app.main:app",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--no-access-log",
        ],
        cwd=ROOT,
        env=environment,
        stdout=output,
        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)

    return process, output, started


def await_ready(process, client):
    started = time.monotonic()
    deadline = started + 360
    last_notice = started
    last_result = "No HTTP response"

    while time.monotonic() < deadline:
        code = process.poll()

        if code is not None:
            raise RuntimeError(
                f"Uvicorn exited before readiness; "
                f"exit code={code}; "
                f"last HTTP result={last_result}"
            )

        try:
            response = client.get("/health", timeout=5)

            last_result = f"HTTP {response.status_code}"

            if response.status_code == 200:
                payload = response.json()

                if payload.get("status") == "ready":
                    print("Local HTTP readiness verified.")
                    return

        except (httpx.TransportError, ValueError) as exc:
            last_result = type(exc).__name__

        now = time.monotonic()

        if now - last_notice >= 15:
            print(
                f"Waiting for readiness: "
                f"{now - started:.0f}s; "
                f"last result: {last_result}",
                flush=True,
            )
            last_notice = now

        time.sleep(1)

    raise TimeoutError(
        f"API readiness timed out; "
        f"last result={last_result}"
    )


def benchmark(client, fixtures):
    rows = []

    for route, payload in fixtures.items():

        def request():
            if payload is None:
                return client.get(route)

            return client.post(route, json=payload)

        warmup = request()

        if warmup.status_code != 200:
            raise RuntimeError(
                f"Warm-up request failed: {route}"
            )

        count = 5 if route.startswith("/support/") else 30

        elapsed = []

        for _ in range(count):
            start = time.perf_counter_ns()

            response = request()

            duration = (
                time.perf_counter_ns() - start
            ) / 1_000_000

            if response.status_code != 200:
                raise RuntimeError(
                    f"Benchmark request failed: {route}"
                )

            elapsed.append(duration)

        values = np.asarray(elapsed, dtype=float)

        p50, p95, p99 = np.percentile(
            values, [50, 95, 99]
        )

        throughput = 1000.0 * count / values.sum()

        rows.append((
            route,
            count,
            float(p50),
            float(p95),
            float(p99),
            float(throughput),
        ))

        print(
            f"{route}: P50={p50:.2f}ms; "
            f"P95={p95:.2f}ms; "
            f"P99={p99:.2f}ms"
        )

    return rows


def validate_request_log(path):
    records = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

    expected = {
        "timestamp", "request_id", "method",
        "route", "status", "latency_ms",
    }

    if not records:
        raise RuntimeError("No request logs produced")

    for record in records:
        assert set(record) == expected
        assert record["latency_ms"] >= 0
        assert isinstance(record["status"], int)

    assert len({
        record["request_id"] for record in records
    }) == len(records)

    assert "LOG_PRIVACY_SENTINEL" not in path.read_text()

    assert any(record["status"] == 422 for record in records)
    assert not any(record["status"] >= 500 for record in records)

    return len(records)


def group_gap(rows, index):
    values = [
        row[index] for row in rows
        if row[index] is not None
    ]

    return max(values) - min(values) if values else None


def main():
    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_directory = OUT / stamp
    run_directory.mkdir()

    request_log = run_directory / "requests.jsonl"

    print("\nData and model acceptance")

    train, test = partitions()

    gates, metrics, eta, risk = release_gates(
        train, test
    )

    for row in gates:
        print(" | ".join(map(str, row)))

    print("\nStatistical distribution checks")

    drift = drift_report(train, test)

    fairness = fairness_report(
        test, eta, risk, metrics["frozen_threshold"]
    )

    print("\nRun in-process ASGI acceptance")

    from fastapi.testclient import TestClient
    from app import main as serving

    serving.LOG_PATH = request_log

    checks = runpy.run_path(
        "tests/api_checks.py"
    )

    started = time.perf_counter()

    with TestClient(
        serving.app,
        raise_server_exceptions=True,
    ) as client:

        health = client.get("/health")

        assert health.status_code == 200, health.text
        assert health.json()["status"] == "ready"

        startup_seconds = (
            time.perf_counter() - started
        )

        print(
            f"Application ready in "
            f"{startup_seconds:.2f} seconds"
        )

        checks["exercise"](client)

        latency = benchmark(
            client,
            checks["cases"](),
        )

    request_count = validate_request_log(request_log)

    sections = [
        "# Part E — Serving and responsible AI",
        "",
        f"Run date: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## 1. API implementation",
        "",
        table(
            ["Endpoint", "Method", "Purpose"],
            [
                ("/health", "GET", "Service readiness"),
                ("/predict/eta", "POST", "Delivery-time prediction"),
                ("/predict/cancel", "POST", "Cancellation-risk prediction"),
                ("/recommend", "POST", "Restaurant recommendations"),
                ("/support/triage", "POST", "Ticket classification"),
                ("/support/answer", "POST", "Grounded policy answer"),
            ],
        ),
        "",
        "The saved training pipelines are used directly. "
        "API results were compared with predictions from the saved models.",
        "",
        "The rating-panel recommender is fitted on the available "
        "observed interactions for serving.",
        "",
        "## 2. Packaging",
        "",
        'Pinned dependencies, a slim Dockerfile and Docker ignore configuration are supplied. Earlier Uvicorn logs confirm model loading and application startup; the server then received SIGTERM before HTTP readiness was verified. API acceptance was therefore executed using the in-process ASGI test client. Docker image execution was not performed.',
        "",
        "## 3. Release gates",
        "",
        table(["Gate", "Result", "Evidence"], gates),
        "",
        table(
            ["Metric", "Measured value"],
            metrics.items(),
        ),
        "",
        "The threshold and model choices remain frozen. "
        "The test partition is used to verify the existing release, "
        "not to tune a replacement.",
        "",
        "## 4. Logging and latency",
        "",
        f"Service startup: {startup_seconds:.3f} seconds.",
        f"Validated structured request logs: {request_count}.",
        "",
        table(
            [
                "Endpoint", "Requests",
                "P50 ms", "P95 ms", "P99 ms",
                "Sequential requests/sec",
            ],
            latency,
        ),
        "",
        'Measurements use sequential in-process ASGI requests after warm-up. They include application execution but exclude real network transport and are not production load-test results. Support endpoints use five measured requests; their tail percentiles have substantial sampling uncertainty.',
        "",
        "## 5. Distribution drift",
        "",
        "KS significance uses a Bonferroni-adjusted level of 0.05/4 "
        "within each comparison. PSI uses reference-derived quantile "
        "bins and a 0.5 pseudocount. PSI >= 0.10 triggers review.",
        "",
        table(
            [
                "Comparison", "Feature", "KS statistic",
                "p-value", "PSI", "Status",
            ],
            drift,
        ),
        "",
        "The shifted test copy adds five kilometres, ten preparation "
        "minutes and increases order value by 50%. Original data is unchanged.",
        "",
        "## 6. Fairness and responsible AI",
        "",
        table(
            [
                "City", "Orders", "Actual cancellations",
                "ETA MAE", "ETA signed error",
                "TPR", "FPR", "TPR 95% CI lower",
                "TPR 95% CI upper",
            ],
            fairness,
        ),
        "",
        f"City MAE gap: {format_value(group_gap(fairness, 3))} minutes.",
        f"City TPR gap: {format_value(group_gap(fairness, 5))}.",
        f"City FPR gap: {format_value(group_gap(fairness, 6))}.",
        "",
        "TPR and FPR disparities of 0.10 or more should trigger "
        "group-level investigation. Signed error identifies systematic "
        "ETA overprediction or underprediction. These are review criteria, "
        "not proof of fairness or grounds for changing the frozen model.",
        "",
        "A five-percentage-point band around the saved cancellation "
        "threshold triggers manual review. Elevated risk receives "
        "additional review; the service does not cancel orders automatically.",
        "",
        "### Privacy controls",
        "",
        table(
            ["Data", "Handling"],
            [
                ("Order and customer identifiers", "Not recorded in request logs"),
                ("Ticket and question text", "Not recorded in request logs"),
                ("Model outputs", "Not recorded in request logs"),
                ("Request identifier", "Randomly generated"),
                ("Latency and status", "Recorded for operational analysis"),
                ("Authentication", "Required before external deployment"),
            ],
        ),
        "",
        "Model cards: `docs/partE_model_cards.md`.",
        "",
        "## 7. Reproduction",
        "",
        "Run from the repository root:",
        "",
        "    PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py",
        "",
        "    PYTHONPATH=. python tests/api_checks.py",
        "",
        "Full fresh-clone training reproduction remains part of "
        "the final project audit.",
        "",
    ]

    report = Path(
        "reports/partE_serving_and_responsible_ai.md"
    )

    report.write_text(
        "\n".join(sections),
        encoding="utf-8",
    )

    evidence = {"transport": "in-process ASGI TestClient",
        "gates": gates,
        "model_metrics": metrics,
        "drift": drift,
        "fairness": fairness,
        "latency": latency,
        "startup_seconds": startup_seconds,
        "request_count": request_count,
    }

    (run_directory / "acceptance.json").write_text(
        json.dumps(
            evidence, indent=2, allow_nan=False
        ) + "\n"
    )

    print("\nPART E AUTOMATED ACCEPTANCE PASSED")
    print("Report:", report)
    print("Runtime evidence:", run_directory)


if __name__ == "__main__":
    main()
