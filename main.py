"""Entry point for the pygame chess game."""

from __future__ import annotations

import logging
import threading

import chess
import pygame

from ai import choose_move
from constants import DEFAULT_AI_MODE, FPS, MINIMAX_DEPTH
from game import ChessGame
from ui import (
    create_fonts,
    create_window,
    draw_color_selection_screen,
    draw_screen,
    get_ai_mode_selector_rect,
    get_moves_panel_rect,
    load_piece_images,
    move_history_visible_rows,
    mode_at_position,
    mouse_to_square,
)


def choose_player_color(
    screen: pygame.Surface,
    title_font: pygame.font.Font,
    body_font: pygame.font.Font,
) -> bool | None:
    white_button, black_button = draw_color_selection_screen(screen, title_font, body_font)

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if white_button.collidepoint(event.pos):
                    return chess.WHITE
                if black_button.collidepoint(event.pos):
                    return chess.BLACK


def search_key(game: ChessGame) -> tuple:
    return (
        game.board.root().fen(), tuple(game.board.move_stack), game.board.fen(),
        game.ai_mode, game.mode_revision, game.minimax_depth, game.human_color,
    )


class SearchThread(threading.Thread):
    """Publish the result only after the UI has captured all mutable inputs."""

    def __init__(self, game: ChessGame, result: dict[str, chess.Move | None]) -> None:
        super().__init__(daemon=True)
        self.key = search_key(game)
        self.mode_revision = game.mode_revision
        self.cancel = threading.Event()
        self.error: str | None = None
        self.result = result
        self.result["move"] = None
        self.board = game.board.copy(stack=True)
        self.mode = game.ai_mode
        self.depth = game.minimax_depth
        self.budget = game.get_ai_time_budget()
        self.book_move = game.opening_move()

    def run(self) -> None:
        try:
            self.result["move"] = self.book_move or choose_move(
                self.board, self.mode, self.depth, self.budget, cancel_event=self.cancel,
            )
        except Exception as exc:
            self.error = repr(exc)
            logging.exception("AI search failed")


def start_ai_search(game: ChessGame, ai_result: dict[str, chess.Move | None]) -> SearchThread:
    thread = SearchThread(game, ai_result)
    thread.start()
    return thread


def finish_ai_search(game: ChessGame, worker: SearchThread) -> bool:
    if worker.is_alive() or worker.cancel.is_set() or game.is_game_over or game.is_human_turn():
        return False
    if worker.key != search_key(game):
        return False
    move = worker.result.get("move")
    if worker.error or move is None or move not in game.board.legal_moves:
        game.search_error = worker.error or f"Invalid or missing AI move: {move}"
        logging.error("%s", game.search_error)
        return False
    return game.apply_ai_move(move)


def run_game(ai_mode: str = DEFAULT_AI_MODE, minimax_depth: int = MINIMAX_DEPTH) -> None:
    screen = create_window()
    piece_images = load_piece_images()
    title_font, body_font, small_font = create_fonts()
    human_color = choose_player_color(screen, title_font, body_font)
    if human_color is None:
        pygame.quit()
        return

    game = ChessGame(ai_mode=ai_mode, human_color=human_color, minimax_depth=minimax_depth)
    clock = pygame.time.Clock()
    ai_thread: SearchThread | None = None
    ai_result: dict[str, chess.Move | None] = {"move": None}
    mode_selector_open = False
    move_scroll_offset = 0
    previous_move_count = 0

    running = True
    while running:
        clock.tick(FPS)
        game.update_clock()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and game.promotion_target is not None:
                if event.key == pygame.K_ESCAPE:
                    game.promotion_target = game.selected_square = None
                elif event.key in (pygame.K_q, pygame.K_r, pygame.K_b, pygame.K_n):
                    game.promote(chess.PIECE_SYMBOLS.index(chr(event.key)))
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and ai_thread is None:
                if mode_selector_open:
                    selected_mode = mode_at_position(*event.pos)
                    if selected_mode is not None:
                        game.set_ai_mode(selected_mode)
                    mode_selector_open = False
                elif get_ai_mode_selector_rect().collidepoint(event.pos):
                    mode_selector_open = True
                elif game.is_human_turn() and game.promotion_target is None:
                    square = mouse_to_square(*event.pos, game.human_color)
                    if square is not None:
                        game.handle_human_click(square, choose_promotion=True)
            elif event.type == pygame.MOUSEWHEEL and get_moves_panel_rect().collidepoint(pygame.mouse.get_pos()):
                visible_rows = move_history_visible_rows(small_font)
                max_offset = max(0, len(game.formatted_move_history()) - visible_rows)
                move_scroll_offset = max(0, min(max_offset, move_scroll_offset + event.y))

        if not running:
            if ai_thread:
                ai_thread.cancel.set()
            break

        if ai_thread:
            if game.is_game_over or game.mode_revision != ai_thread.mode_revision:
                ai_thread.cancel.set()
            if not ai_thread.is_alive():
                finish_ai_search(game, ai_thread)
                ai_thread = None
        elif not game.is_game_over and not game.is_human_turn() and not game.search_error:
            mode_selector_open = False
            ai_result = {"move": None}
            ai_thread = start_ai_search(game, ai_result)

        move_count = len(game.move_history_san)
        if move_count != previous_move_count:
            move_scroll_offset = 0
            previous_move_count = move_count

        draw_screen(
            screen=screen,
            board=game.board,
            piece_images=piece_images,
            title_font=title_font,
            body_font=body_font,
            small_font=small_font,
            turn_text=game.turn_indicator_text(ai_thinking=ai_thread is not None),
            opening_text=game.get_opening_text(),
            move_history_lines=game.formatted_move_history(),
            clock_text=game.get_clock_text(),
            last_move=game.last_move,
            human_color=game.human_color,
            ai_mode=game.ai_mode,
            ai_thinking=ai_thread is not None,
            mode_selector_open=mode_selector_open,
            move_scroll_offset=move_scroll_offset,
            selected_square=game.selected_square,
            legal_targets=game.get_legal_targets(game.selected_square),
        )

    pygame.quit()


if __name__ == "__main__":
    run_game()
