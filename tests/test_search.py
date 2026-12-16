import unittest

import chess

from ai import SearchConfig, SearchState, SearchStats, choose_move_with_stats, minimax
from engine.transposition import Bound, Entry, MATE, TranspositionTable, adjust_mate, table_key


class SearchTests(unittest.TestCase):
    def test_order_and_table_preserve_score(self):
        for fen in (chess.STARTING_FEN, "4k3/8/8/3pP3/8/8/8/R3K2R w KQ d6 0 2",
                    "7k/8/6K1/8/8/8/8/R7 w - - 149 90"):
            for qdepth in (0, 2):
                scores = set()
                board = chess.Board(fen)
                for order in ("natural", "classical"):
                    for size in (0, 256):
                        result = choose_move_with_stats(
                            board, "minimax", 2, config=SearchConfig(order, qdepth, size)
                        )
                        scores.add(result.score)
                        self.assertIn(result.move, board.legal_moves)
                        self.assertFalse(board.move_stack)
                self.assertEqual(len(scores), 1)

    def test_exact_hit_and_draw_are_separate(self):
        state = SearchState(SearchConfig())
        board = chess.Board("7k/8/6K1/8/8/8/8/R7 w - - 0 1")
        stats = SearchStats()

        def search():
            return minimax(board, 2, -float("inf"), float("inf"), True, "classic",
                           None, stats=stats, state=state)

        original = search()
        self.assertGreater(original[0], 0)
        self.assertEqual(search(), original)
        self.assertGreater(stats.tt_hits, 0)
        board.halfmove_clock = 150
        self.assertEqual(search(), (0, None))

    def test_bounds_mate_and_replacement(self):
        move = chess.Move.from_uci("e2e4")
        for bound, window in [(Bound.LOWER, (1, 4)), (Bound.UPPER, (6, 9))]:
            entry = Entry(3, move, 5, bound)
            self.assertIsNone(entry.probe(3, 0, 1, 9))
            self.assertEqual(entry.probe(3, 0, *window), 5)
            self.assertIsNone(entry.probe(2, 0, *window))
        for sign in (-1, 1):
            score = adjust_mate(sign * (MATE - 8), 5)
            deep = Entry(4, move, score, Bound.EXACT)
            self.assertEqual(deep.probe(4, 2, -10, 10), sign * (MATE - 5))
        table = TranspositionTable(1)
        table.put((1,), deep)
        table.put((2,), entry)
        self.assertEqual(table.get((1,)), deep)
        self.assertIsNone(table.get((2,)))

    def test_keys_respect_reversible_history_and_clock(self):
        board = chess.Board()
        for san in ["Nf3", "Nf6", "Ng1", "Ng8"] * 3:
            board.push_san(san)
        fresh = chess.Board(board.fen())
        self.assertNotEqual(table_key(board, 4), table_key(fresh, 4))
        self.assertNotEqual(table_key(fresh, 4), table_key(chess.Board(), 4))

    def test_quiescence_resolves_recapture_and_quiet_evasion(self):
        board = chess.Board("3rk3/8/8/3p4/8/8/8/3QK3 w - - 0 1")
        static = choose_move_with_stats(board, "minimax", 1, config=SearchConfig(qdepth=0))
        extended = choose_move_with_stats(board, "minimax", 1)
        self.assertEqual(static.move.uci(), "d1d5")
        self.assertNotEqual(extended.move, static.move)
        board = chess.Board("4r1k1/8/8/8/8/8/8/4K3 w - - 0 1")
        stats = SearchStats()
        _, move = minimax(board, 0, -float("inf"), float("inf"), True, "classic", None, stats)
        self.assertIn(move, board.legal_moves)
        self.assertGreater(stats.qnodes, 0)
        self.assertFalse(board.move_stack)
