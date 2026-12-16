"""Depth-specific alpha-beta entries, local to one iterative search."""

from dataclasses import dataclass
from enum import Enum, auto

import chess

MATE = 100000


class Bound(Enum):
    EXACT = auto()
    LOWER = auto()
    UPPER = auto()


def position_id(board: chess.Board) -> tuple:
    return (
        board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings,
        board.occupied_co[chess.WHITE], board.turn, board.castling_rights, board.ep_square if board.ep_square is not None else -1,
    )


def table_key(board: chess.Board, horizon: int) -> tuple:
    # Five occurrences need at least 16 reversible plies. Beyond that threshold
    # retain the complete reversible path, including the starting position.
    history = ()
    if board.halfmove_clock + horizon >= 16 and board.halfmove_clock:
        past = board.copy(stack=board.halfmove_clock)
        history = (position_id(past.root()), tuple(past.move_stack))
    return position_id(board), board.halfmove_clock, history


def adjust_mate(score: float, offset: int) -> float:
    if abs(score) >= MATE - 1000:
        return score + (offset if score > 0 else -offset)
    return score


@dataclass(frozen=True)
class Entry:
    depth: int
    move: chess.Move
    score: float
    bound: Bound

    def probe(self, depth: int, ply: int, alpha: float, beta: float) -> float | None:
        if self.depth != depth:
            return None
        score = adjust_mate(self.score, -ply)
        if self.bound == Bound.EXACT:
            return score
        if self.bound == Bound.LOWER and score >= beta:
            return score
        if self.bound == Bound.UPPER and score <= alpha:
            return score
        return None


class TranspositionTable:
    """Direct mapped. Verify the full key and prefer deeper entries on collision."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.slots: dict[int, tuple[tuple, Entry]] = {}

    def get(self, key: tuple) -> Entry | None:
        slot = self.slots.get(hash(key[:2]) % self.capacity)
        return slot[1] if slot and slot[0] == key else None

    def put(self, key: tuple, entry: Entry) -> None:
        index = hash(key[:2]) % self.capacity
        current = self.slots.get(index)
        if current is None or entry.depth >= current[1].depth:
            self.slots[index] = key, entry
