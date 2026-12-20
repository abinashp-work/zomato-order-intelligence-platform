"""Process-local prediction metrics and privacy-minimised JSON logs."""

import json
import threading

from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


class Monitor:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.total = 0
        self.errors = 0
        self.flags = deque(maxlen=100)
        self.latencies = deque(maxlen=10000)

    def record(self, endpoint, status, latency_ms, details=None):
        details = details or {}

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": details.get("model_version"),
            "endpoint": endpoint,
            "prediction": details.get("prediction"),
            "confidence": details.get("confidence"),
            "latency_ms": round(float(latency_ms), 6),
            "status": int(status),
        }

        with self.lock:
            self.total += 1
            self.errors += int(status >= 400)
            self.latencies.append(float(latency_ms))

            if status == 200 and "flag" in details:
                self.flags.append(int(details["flag"]))

            with self.path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, allow_nan=False) + "\n")

    def snapshot(self):
        with self.lock:
            values = list(self.latencies)
            p = np.percentile(values, [50, 95, 99]).tolist() if values else [None] * 3

            return {
                "total_predictions": self.total,
                "total_errors": self.errors,
                "last_100_flag_share": (
                    sum(self.flags) / len(self.flags) if self.flags else None
                ),
                "rolling_flag_count": len(self.flags),
                "latency_sample_count": len(values),
                "p50_ms": p[0],
                "p95_ms": p[1],
                "p99_ms": p[2],
            }
