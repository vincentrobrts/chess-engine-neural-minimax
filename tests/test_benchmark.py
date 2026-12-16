from pathlib import Path
import unittest

import chess

from benchmark import annotate_quality, load_positions, run_benchmark
from policy.encoding import position_key
from training.prepare_data import split_for_key


class BenchmarkTests(unittest.TestCase):
    def test_test_split_and_repeated_search(self):
        path = Path(__file__).parents[1] / "benchmarks" / "positions.jsonl"
        positions = load_positions(str(path), 100)
        self.assertEqual(len(set(positions)), 16)
        for _, fen in positions:
            self.assertEqual(split_for_key(position_key(chess.Board(fen))), "test")
        rows = run_benchmark(depth=2, modes=["natural", "classical"], runs=2,
                             time_ms=None, warmup=False, positions=positions[3:4])
        for mode in ("natural", "classical"):
            self.assertEqual(len({(r.score, r.nodes, r.cutoffs, r.selected_move)
                                  for r in rows if r.mode == mode}), 1)
        self.assertEqual(len(rows), 4)
        for row in annotate_quality(rows, dict(positions), 2):
            self.assertEqual(row.reference_loss, 0)
