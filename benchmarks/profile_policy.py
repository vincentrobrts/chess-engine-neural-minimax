"""Isolate CPU inference from tree size and search order."""

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter

import chess
import torch

from benchmark import environment
from neural_eval import get_neural_scorer


def profile(threads: int, repeats: int = 50) -> dict:
    torch.set_num_threads(threads)
    scorer = get_neural_scorer()
    board = chess.Board()
    samples = []
    for index in range(repeats + 5):
        scorer.clear_cache()
        scorer.reset_forward_pass_count()
        started = perf_counter()
        scorer.score_legal_moves(board)
        elapsed = (perf_counter() - started) * 1000
        if index >= 5:
            samples.append((scorer.forward_ms, elapsed))
    return {
        "threads": threads, "samples": samples,
        "median_forward_ms": statistics.median(row[0] for row in samples),
        "median_scoring_ms": statistics.median(row[1] for row in samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    scorer = get_neural_scorer()
    if not scorer.available:
        raise SystemExit(scorer.load_error)
    data = {"environment": environment(True), "columns": ["forward_ms", "scoring_ms"]}
    data["profiles"] = [profile(n) for n in dict.fromkeys([torch.get_num_threads(), 1, 2, 4])]
    args.json.parent.mkdir(exist_ok=True, parents=True)
    args.json.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
