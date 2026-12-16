import threading
import unittest
from unittest.mock import patch

import chess

from ai import choose_move_with_stats, evaluate_board
from game import ChessGame
from main import finish_ai_search, start_ai_search
from opening_book import OpeningBook, OpeningLine


class GameFlowTests(unittest.TestCase):
    def setUp(self):
        with patch.object(OpeningBook, "_load_lines", return_value=[]):
            self.game = ChessGame("minimax", human_color=chess.BLACK, minimax_depth=1)
        self.line = OpeningLine("C20", "Test", ["e4", "e5", "Nf3"])
        self.game.opening_book.lines = [self.line]

    def worker(self):
        worker = start_ai_search(self.game, {})
        worker.join(5)
        self.assertFalse(worker.is_alive())
        return worker

    def test_live_book_line_persists_and_expires(self):
        game = self.game
        with patch.object(game.opening_book, "choose_opening", return_value=self.line) as pick:
            self.assertTrue(finish_ai_search(game, self.worker()))
            self.assertIs(game.active_opening, self.line)
            game.handle_human_click(chess.E7)
            self.assertTrue(game.handle_human_click(chess.E5))
            self.assertTrue(finish_ai_search(game, self.worker()))
            pick.assert_called_once()
        self.assertEqual(game.move_history_san, self.line.san_moves)
        self.assertFalse(game.opening_book_enabled)
        self.assertIn("finished", game.opening_status)

    def test_deviation_returns_to_search(self):
        game = self.game
        finish_ai_search(game, self.worker())
        game.handle_human_click(chess.C7)
        game.handle_human_click(chess.C5)
        self.assertFalse(game.opening_book_enabled)
        self.assertIn("broken", game.opening_status)
        with patch("main.choose_move", return_value=chess.Move.from_uci("d2d4")) as search:
            self.assertTrue(finish_ai_search(game, self.worker()))
            search.assert_called_once()

    def test_stale_result_mode_history_and_timeout(self):
        game = self.game
        worker = self.worker()
        game.set_ai_mode("random")
        game.set_ai_mode("minimax")
        self.assertFalse(finish_ai_search(game, worker))
        worker = self.worker()
        game.board.push_san("Nf3")
        game.board.push_san("Nf6")
        self.assertFalse(finish_ai_search(game, worker))
        game.board.reset()
        worker = self.worker()
        game.white_time = 0.001
        game.turn_started_at -= 1
        self.assertFalse(finish_ai_search(game, worker))
        self.assertEqual(game.timeout_winner, "Black")
        self.assertFalse(game.board.move_stack)

    def test_missing_illegal_and_failed_results(self):
        game = self.game
        game.opening_book_enabled = False
        for value in (None, chess.Move.from_uci("e2e5"), RuntimeError("failure")):
            with patch("main.choose_move", side_effect=[value]), self.assertLogs(level="ERROR"):
                self.assertFalse(finish_ai_search(game, self.worker()))
            self.assertTrue(game.search_error)
            self.assertFalse(game.board.move_stack)
            game.set_ai_mode("minimax")
            self.assertIsNone(game.search_error)

    def test_special_moves(self):
        for fen, uci in [
            ("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1", "e1g1"),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", "e5d6"),
            *(("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8" + p) for p in "qrbn"),
        ]:
            game = self.game
            game.human_color = chess.WHITE
            game.board = chess.Board(fen)
            move = chess.Move.from_uci(uci)
            game.handle_human_click(move.from_square)
            game.handle_human_click(move.to_square, choose_promotion=True)
            if move.promotion:
                self.assertTrue(game.promote(move.promotion))
            self.assertEqual(game.board.peek(), move)

    def test_automatic_draws_and_mate(self):
        for fen, score in [
            ("7k/6Q1/6K1/8/8/8/8/8 b - - 150 90", 100000),
            ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 0),
            ("7k/8/6K1/8/8/8/8/8 w - - 0 1", 0),
            ("7k/8/6K1/8/8/8/8/R7 w - - 150 90", 0),
        ]:
            board = chess.Board(fen)
            self.assertEqual(evaluate_board(board), score)
            for mode in ("random", "minimax"):
                self.assertIsNone(choose_move_with_stats(board, mode).move)

    def test_claims_and_repetition_history(self):
        board = chess.Board("7k/8/6K1/8/8/8/8/R7 w - - 100 60")
        self.assertTrue(board.can_claim_fifty_moves())
        self.assertGreater(evaluate_board(board), 0)
        board = chess.Board()
        for cycle in range(4):
            for move in ["Nf3", "Nf6", "Ng1", "Ng8"]:
                board.push_san(move)
            result = choose_move_with_stats(board.copy(stack=True), "minimax", depth=1)
            self.assertEqual(result.move is None, cycle == 3)
        self.assertEqual(result.score, 0)

    def test_running_worker_cancel_preserves_both_boards(self):
        game = self.game
        game.opening_book_enabled = False
        entered = threading.Event()
        release = threading.Event()

        def pause_leaf(*args):
            entered.set()
            release.wait(3)
            return 0

        with patch("ai.evaluate_nonterminal", side_effect=pause_leaf):
            worker = start_ai_search(game, {})
            try:
                self.assertTrue(entered.wait(3))
                self.assertTrue(worker.is_alive())
                self.assertFalse(game.board.move_stack)
                worker.cancel.set()
            finally:
                release.set()
                worker.join(5)
        self.assertFalse(worker.board.move_stack)
        self.assertFalse(finish_ai_search(game, worker))
        self.assertFalse(game.board.move_stack)

    def test_timeout_and_cancellation(self):
        board = chess.Board()
        result = choose_move_with_stats(board, "minimax", time_limit_seconds=0)
        self.assertTrue(result.stats.timed_out)
        self.assertIn(result.move, board.legal_moves)
        cancel = threading.Event()
        cancel.set()
        result = choose_move_with_stats(board, "minimax", cancel_event=cancel)
        self.assertTrue(result.stats.cancelled)
        self.assertIsNone(result.move)
        self.assertFalse(board.move_stack)
