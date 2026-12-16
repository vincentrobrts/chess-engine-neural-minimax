"""Generate the test suite using the original model's split rule."""

import json
from pathlib import Path
import random

import chess

from opening_book import OpeningBook
from policy.encoding import position_key
from training.prepare_data import split_for_key


def sample(seed: int = 42, count: int = 4) -> list[dict]:
    rng = random.Random(seed)
    lines = OpeningBook().lines
    rng.shuffle(lines)
    groups = {name: [] for name in ("opening", "middlegame", "tactical", "endgame")}
    seen = set()

    def consider(board: chess.Board, group: str) -> None:
        key = position_key(board)
        if key in seen or split_for_key(key) != "test" or len(groups[group]) >= count:
            return
        if board.is_valid() and not board.is_game_over() and board.legal_moves.count() >= 2:
            seen.add(key)
            groups[group].append(board.fen())

    for line in lines:
        board = chess.Board()
        for san in line.san_moves:
            board.push_san(san)
        if board.is_check() or len(list(board.generate_legal_captures())) >= 4:
            consider(board, "tactical")
        elif 5 <= board.ply() <= 10:
            consider(board, "opening")
        elif board.ply() >= 18:
            consider(board, "middlegame")
        if all(len(groups[group]) == count for group in ("opening", "middlegame", "tactical")):
            break

    for _ in range(10000):
        if len(groups["endgame"]) == count:
            break
        board = chess.Board(None)
        board.turn = rng.choice([True, False])
        pieces = rng.choice(["KkPpp", "KkRrP", "KkBpP", "KkNPp"])
        for square, symbol in zip(rng.sample(range(64), len(pieces)), pieces):
            board.set_piece_at(square, chess.Piece.from_symbol(symbol))
        consider(board, "endgame")
    if any(len(group) != count for group in groups.values()):
        raise ValueError("Insufficient eligible positions")
    return [
        {"name": f"{name}-{index + 1}", "fen": group[index], "split": "test"}
        for index in range(count) for name, group in groups.items()
    ]


if __name__ == "__main__":
    path = Path(__file__).with_name("positions.jsonl")
    path.write_text("".join(json.dumps(row) + "\n" for row in sample()), encoding="utf-8")
