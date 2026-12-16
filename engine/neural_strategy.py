"""Ordering experiments share the same classical evaluation."""

import chess

STRATEGIES = ("natural", "classical", "full", "root", "first", "adaptive", "hybrid")
NEURAL = frozenset(STRATEGIES[2:])


def use_policy(strategy: str, ply: int, depth: int, width: int, plies: int) -> bool:
    if strategy == "root":
        return ply == 0
    if strategy == "first":
        return ply < plies
    if strategy == "adaptive":
        return depth >= 3 and width >= 16
    return strategy in ("full", "hybrid")


def blend(classical: list[chess.Move], policy: list[chess.Move]) -> list[chess.Move]:
    """Equal-weight rank sum. Stable ties favor the classical order."""
    rank = {move: index for index, move in enumerate(policy)}
    ranked = sorted(enumerate(classical), key=lambda item: item[0] + rank[item[1]])
    return [move for _, move in ranked]
