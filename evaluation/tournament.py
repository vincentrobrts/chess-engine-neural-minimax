"""Paired, color-reversed matches with a soft per-move clock."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
from statistics import mean

import chess

from ai import SearchConfig, choose_move_with_stats
from benchmark import environment
from engine.neural_strategy import NEURAL, STRATEGIES
from neural_eval import get_neural_scorer, torch
from opening_book import OpeningBook
from policy.encoding import position_key
from training.prepare_data import split_for_key


def sample_openings(pairs: int, seed: int) -> list[list[str]]:
    lines = OpeningBook().lines
    random.Random(seed).shuffle(lines)
    excluded = Path(__file__).parents[1] / "benchmarks" / "positions.jsonl"
    seen = {position_key(chess.Board(json.loads(row)["fen"]))
            for row in excluded.read_text(encoding="utf-8").splitlines()}
    openings = []
    for line in lines:
        if len(line.san_moves) < 8:
            continue
        board = chess.Board()
        for san in line.san_moves[:8]:
            board.push_san(san)
        key = position_key(board)
        if key not in seen and split_for_key(key) == "test" and not board.is_game_over():
            seen.add(key)
            openings.append([move.uci() for move in board.move_stack])
            if len(openings) == pairs:
                return openings
    raise ValueError(f"Only {len(openings)} eligible eight-ply openings")


def prepare_worker(threads: int, neural: bool) -> None:
    if torch:
        torch.set_num_threads(threads)
    if neural:
        scorer = get_neural_scorer()
        if not scorer.available:
            raise RuntimeError(scorer.load_error)
        scorer.score_legal_moves(chess.Board())


def play_game(opening: list[str], white: str, black: str, time_ms: float, max_plies: int) -> dict:
    board = chess.Board()
    for move in opening:
        board.push_uci(move)
    moves = []
    stats = {side: Counter() for side in (white, black)}
    while len(moves) < max_plies and not board.is_game_over():
        mode = white if board.turn else black
        if mode in NEURAL:
            get_neural_scorer().clear_cache()
        result = choose_move_with_stats(
            board, "minimax", depth=64, time_limit_seconds=time_ms / 1000,
            config=SearchConfig(mode),
        )
        if result.move not in board.legal_moves or result.stats.policy_error:
            raise RuntimeError(f"Invalid search from {mode}: {result.stats}")
        stats[mode].update(
            moves=1, elapsed_ms=result.stats.elapsed_ms,
            deadline_overruns=int(result.stats.elapsed_ms > time_ms),
            depth_zero=int(result.stats.depth_completed == 0),
            depth_sum=result.stats.depth_completed, forwards=result.stats.neural_forward_passes,
        )
        board.push(result.move)
        moves.append(result.move.uci())
    outcome = board.outcome(claim_draw=False)
    return {
        "white": white, "black": black, "opening": opening, "moves": " ".join(moves),
        "result": outcome.result() if outcome else "1/2-1/2",
        "termination": outcome.termination.name if outcome else "PLY_CAP",
        "stats": stats,
    }


def play_pair(task: tuple) -> list[dict]:
    opening, challenger, time_ms, max_plies, reverse = task
    colors = [("classical", challenger), (challenger, "classical")]
    if reverse:
        colors.reverse()
    return [play_game(opening, white, black, time_ms, max_plies) for white, black in colors]


def summarize(games: list[dict], challenger: str, seed: int) -> dict:
    scores = defaultdict(list)
    counts = Counter()
    for game in games:
        if challenger not in (game["white"], game["black"]):
            continue
        result = game["result"]
        if result not in ("1-0", "0-1", "1/2-1/2"):
            raise ValueError("Incomplete game")
        won = (result == "1-0") == (game["white"] == challenger)
        score = 0.5 if result == "1/2-1/2" else float(won)
        counts[score] += 1
        scores[tuple(game["opening"])].append(score)
    if not scores or any(len(pair) != 2 for pair in scores.values()):
        raise ValueError("Expected complete pairs")
    pair_scores = [mean(pair) for pair in scores.values()]
    rng = random.Random(seed)
    samples = sorted(mean(rng.choices(pair_scores, k=len(pair_scores))) for _ in range(5000))
    return {
        "wins": counts[1], "draws": counts[0.5], "losses": counts[0],
        "points_fraction": mean(pair_scores), "pairs": len(pair_scores),
        "bootstrap_95": [samples[125], samples[4874]] if len(pair_scores) > 1 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=50, help="Paired openings per challenger")
    parser.add_argument("--challenger", action="append", choices=[s for s in STRATEGIES if s != "classical"])
    parser.add_argument("--time-ms", type=float, default=250)
    parser.add_argument("--max-plies", type=int, default=320)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", default="matches.json")
    args = parser.parse_args()
    if min(args.pairs, args.time_ms, args.max_plies, args.workers, args.threads) <= 0:
        parser.error("Counts and time must be positive")
    modes = list(dict.fromkeys(args.challenger or ["full", "root"]))
    openings = sample_openings(args.pairs, args.seed)
    neural = bool(NEURAL.intersection(modes))
    prepare_worker(args.threads, neural)
    tasks = [
        (opening, mode, args.time_ms, args.max_plies, index % 2)
        for index, opening in enumerate(openings) for mode in modes
    ]
    games = []
    with ProcessPoolExecutor(args.workers, initializer=prepare_worker,
                             initargs=(args.threads, neural)) as pool:
        for pair in pool.map(play_pair, tasks):
            games.extend(pair)
            print(f"{len(games)}/{len(tasks) * 2} games", flush=True)
    summary = {mode: summarize(games, mode, args.seed) for mode in modes}
    payload = {"environment": environment(neural), "settings": vars(args), "summary": summary,
               "games": games}
    path = Path(args.json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
