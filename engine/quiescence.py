"""Tactical extensions. The caller checks terminal outcomes before stand pat."""

import chess


def tactical_moves(board: chess.Board, in_check: bool) -> list[chess.Move]:
    if in_check:
        return list(board.legal_moves)
    moves = list(board.generate_legal_captures())
    promotion_rank = chess.BB_RANK_7 if board.turn else chess.BB_RANK_2
    pawns = board.pawns & board.occupied_co[board.turn] & promotion_rank
    if pawns:
        moves.extend(board.generate_legal_moves(from_mask=pawns, to_mask=~board.occupied))
    return moves
