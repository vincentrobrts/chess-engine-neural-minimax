"""Classical move ordering with search-local quiet cutoff history."""

from collections import defaultdict

import chess


class MoveOrdering:
    def __init__(self) -> None:
        self.killers: dict[int, list[chess.Move]] = defaultdict(list)
        self.history: dict[tuple[bool, chess.Move], int] = {}
        self.pv: dict[int, list[chess.Move]] = {}

    def cutoff(self, board: chess.Board, move: chess.Move, ply: int, depth: int) -> None:
        if board.is_capture(move) or move.promotion:
            return
        killers = self.killers[ply]
        if move in killers:
            killers.remove(move)
        killers.insert(0, move)
        del killers[2:]
        key = board.turn, move
        self.history[key] = self.history.get(key, 0) + depth * depth

    def rank(self, board: chess.Board, moves: list[chess.Move], ply: int,
             preferred: chess.Move | None = None) -> list[chess.Move]:
        killers = self.killers[ply]

        def priority(move: chess.Move) -> tuple[int, int]:
            if move == preferred:
                return 4, 0
            if move.promotion or board.is_capture(move):
                # Piece type IDs increase with value. En passant has an empty target.
                victim = board.piece_type_at(move.to_square) or chess.PAWN
                attacker = board.piece_type_at(move.from_square) or 0
                return 3, 8 * (victim + (move.promotion or 0)) - attacker
            if move in killers:
                return 2, -killers.index(move)
            return 1, self.history.get((board.turn, move), 0)

        return sorted(moves, key=priority, reverse=True)
