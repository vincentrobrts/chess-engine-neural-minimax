import unittest
from unittest.mock import patch

import chess

from evaluation.tournament import play_game, play_pair, summarize


class TournamentTests(unittest.TestCase):
    def test_pair_swaps_colors_and_records_cap(self):
        games = play_pair((["e2e4"], "natural", 10, 2, False))
        self.assertEqual(games[0]["white"], games[1]["black"])
        self.assertEqual(games[0]["opening"], games[1]["opening"])
        for game in games:
            self.assertEqual(game["termination"], "PLY_CAP")
            board = chess.Board()
            for uci in game["opening"] + game["moves"].split():
                board.push_uci(uci)
        self.assertEqual(summarize(games, "natural", 42)["draws"], 2)

    def test_checkmate_takes_priority_at_limit(self):
        with patch("evaluation.tournament.choose_move_with_stats") as search:
            result = search.return_value
            result.move = chess.Move.from_uci("d8h4")
            result.stats.policy_error = None
            result.stats.elapsed_ms = 1
            result.stats.depth_completed = 1
            result.stats.neural_forward_passes = 0
            game = play_game(["f2f3", "e7e5", "g2g4"], "classical", "root", 10, 1)
        self.assertEqual((game["result"], game["termination"]), ("0-1", "CHECKMATE"))

    def test_reporting_uses_challenger_perspective_and_pairs(self):
        games = [
            {"opening": [opening], "white": white, "black": black, "result": result}
            for opening, results in (("e2e4", ["1-0", "0-1"]), ("d2d4", ["0-1", "1/2-1/2"]))
            for (white, black), result in zip([("root", "classical"), ("classical", "root")], results)
        ]
        summary = summarize(games, "root", 42)
        self.assertEqual([summary[k] for k in ("wins", "draws", "losses")], [2, 1, 1])
        self.assertEqual(summary["points_fraction"], 0.625)
        self.assertEqual(summary["bootstrap_95"], [0.25, 1.0])
        with self.assertRaises(ValueError):
            summarize(games[:-1], "root", 42)
