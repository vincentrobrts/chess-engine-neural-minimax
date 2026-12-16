import unittest
from unittest.mock import patch

import chess

from ai import SearchConfig, choose_move_with_stats
from constants import NEURAL_MODEL_PATH
from engine.neural_strategy import STRATEGIES, use_policy
from policy.inference import PolicyMoveScorer, torch


class StrategyTests(unittest.TestCase):
    def test_failed_model_falls_back_to_classical(self):
        scorer = PolicyMoveScorer("missing.pt")
        self.assertFalse(scorer.available)
        board = chess.Board()
        with patch("ai.get_neural_scorer", return_value=scorer):
            result = choose_move_with_stats(board, "minimax_policy_ordered", 2)
        self.assertTrue(result.stats.policy_error)
        self.assertIn(result.move, board.legal_moves)
        self.assertEqual(result.score, choose_move_with_stats(board, "minimax", 2).score)

    def test_decisions(self):
        self.assertTrue(use_policy("adaptive", 2, 3, 16, 2))
        self.assertFalse(use_policy("adaptive", 0, 2, 40, 2))
        self.assertFalse(use_policy("first", 2, 5, 30, 2))
        self.assertFalse(use_policy("root", 1, 4, 40, 2))

    @unittest.skipIf(torch is None, "requires torch")
    def test_real_orderings_and_telemetry(self):
        board = chess.Board()
        scores = set()
        scorer = PolicyMoveScorer(NEURAL_MODEL_PATH, cache_size=1)
        self.assertTrue(scorer.available, scorer.load_error)
        with patch("ai.get_neural_scorer", return_value=scorer), patch(
            "ai.evaluate_neural_proxy", side_effect=AssertionError("unexpected proxy")
        ):
            for order in STRATEGIES:
                scorer.clear_cache()
                result = choose_move_with_stats(board, "minimax", 2, config=SearchConfig(order))
                self.assertIn(result.move, board.legal_moves)
                scores.add(result.score)
                stats = result.stats
                if order == "root":
                    self.assertEqual((stats.neural_forward_passes, stats.cache_hits), (1, 1))
                    self.assertGreater(stats.inference_ms, stats.forward_ms)
                    self.assertGreater(stats.forward_ms, 0)
                self.assertLessEqual(stats.cache_bytes, 1968 * 4)
        self.assertEqual(len(scores), 1)
        self.assertEqual(set(scorer.score_legal_moves(board)), set(board.legal_moves))

    @unittest.skipIf(torch is None, "requires torch")
    def test_cache_distinguishes_uncapturable_ep_input(self):
        scorer = PolicyMoveScorer(NEURAL_MODEL_PATH)
        board = chess.Board()
        board.push_san("e4")
        scorer.score_legal_moves(board)
        scorer.score_legal_moves(chess.Board(board.fen()))
        self.assertEqual(scorer.forward_pass_count, 2)
