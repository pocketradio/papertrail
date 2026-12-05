from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def summarize_stats(path: Path) -> dict[str, object]:
    rows = [
        row
        for row in csv.DictReader(path.open(newline="", encoding="utf-8"))
        if row["Name"] != "Aggregated"
    ]
    if not rows:
        raise ValueError("load statistics file is empty")
    request_count = sum(int(row["Request Count"]) for row in rows)
    failure_count = sum(int(row["Failure Count"]) for row in rows)
    p95 = max(float(row["95%"]) for row in rows)
    return {
        "request_count": request_count,
        "failure_count": failure_count,
        "failure_rate": failure_count / request_count if request_count else 0.0,
        "throughput_per_second": sum(float(row["Requests/s"]) for row in rows),
        "p95_latency_ms": p95,
        "requests": [
            {
                "name": row["Name"],
                "method": row["Type"],
                "request_count": int(row["Request Count"]),
                "failure_count": int(row["Failure Count"]),
                "p95_latency_ms": float(row["95%"]),
            }
            for row in rows
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stats", type=Path)
    parser.add_argument("--output", type=Path, default=Path("loadtest/results.json"))
    args = parser.parse_args()
    result = summarize_stats(args.stats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
