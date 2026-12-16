"""Isolate quiescence and transposition costs under classical ordering."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from ai import SearchConfig
from benchmark import environment, load_positions, run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", required=True, type=Path)
    args = parser.parse_args()
    positions = load_positions("benchmarks/positions.jsonl", 16)
    records = []
    for qdepth in (0, 3):
        for size in (0, 32768):
            rows = run_benchmark(
                depth=3, modes=["classical"], runs=2, time_ms=None, warmup=True,
                positions=positions, config=SearchConfig("classical", qdepth, size),
            )
            records.extend(dict(asdict(row), qdepth=qdepth, tt_size=size) for row in rows)
        for name, _ in positions:
            scores = {r["score"] for r in records if r["qdepth"] == qdepth and r["position"] == name}
            if len(scores) != 1:
                raise RuntimeError(f"Table changed score at {name}, qdepth={qdepth}")
    payload = {
        "environment": environment(False), "positions": dict(positions),
        "experiment": "classical_ablation", "warmup": True, "records": records,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
