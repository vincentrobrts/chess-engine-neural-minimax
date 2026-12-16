"""Run repeated fixed-position benchmarks for the chess AI search modes."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import hashlib
import importlib.metadata
import subprocess
import json
import os
import platform
import statistics
import sys

try:
    import chess

    import neural_eval
    from ai import SearchConfig, SearchResult, choose_move_with_stats, minimax
    from engine.neural_strategy import NEURAL, STRATEGIES
    from constants import (
        AI_MODE_MINIMAX,
        AI_MODE_MINIMAX_POLICY_ORDERED,
        AI_MODES,
    )
    from neural_eval import get_neural_scorer
except ImportError as exc:  # pragma: no cover - depends on local environment
    raise SystemExit(
        f"Missing dependency: {exc}. Install project dependencies with "
        "`pip install -r requirements.txt` before running benchmarks."
    ) from exc


BENCHMARK_POSITIONS = [
    (
        "Starting position",
        chess.STARTING_FEN,
    ),
    (
        "Early Italian",
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 3",
    ),
    (
        "Tactical middlegame",
        "r2q1rk1/ppp2ppp/2n2n2/2bpp3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8",
    ),
    (
        "Quiet middlegame",
        "r1bq1rk1/pp1n1ppp/2pbpn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 8",
    ),
    (
        "Simple endgame",
        "8/5pk1/6p1/8/4P3/6P1/5PK1/8 w - - 0 1",
    ),
]

NEURAL_MODES = {mode for mode, config in AI_MODES.items() if config.uses_neural} | NEURAL
SEARCH_MODES = [
    mode
    for mode, config in AI_MODES.items()
    if config.evaluation_mode is not None
]


@dataclass(frozen=True)
class BenchmarkRecord:
    position: str
    mode: str
    run: int
    requested_depth: int
    selected_move: str
    score: float | None
    elapsed_ms: float
    nodes: int
    leaf_nodes: int
    cutoffs: int
    nodes_per_second: float
    depth_completed: int
    neural_forward_passes: int
    timed_out: bool
    qnodes: int = 0
    tt_hits: int = 0
    inference_ms: float = 0.0
    forward_ms: float = 0.0
    cache_hits: int = 0
    cache_bytes: int = 0
    reference_loss: float | None = None


@dataclass(frozen=True)
class SummaryRecord:
    position: str
    mode: str
    runs: int
    runtimes_ms: list[float]
    mean_ms: float
    median_ms: float
    std_ms: float
    median_nodes: float
    median_leaf_nodes: float
    median_cutoffs: float
    median_neural_forward_passes: float
    median_depth_completed: float
    moves: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark chess AI search modes.")
    parser.add_argument(
        "--depth",
        type=int,
        help="Depth limit (default 2, or 64 for timed searches).",
    )
    parser.add_argument(
        "--mode",
        action="append",
        choices=SEARCH_MODES,
        help="Mode to benchmark. Repeat to run multiple modes. Default: all search modes.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Measured runs per position after warm-up. Default: 5.",
    )
    parser.add_argument(
        "--time-ms",
        type=float,
        default=None,
        help="Optional per-move search time limit in milliseconds.",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip the unmeasured warm-up run.",
    )
    parser.add_argument(
        "--positions-file",
        default=None,
        help="Optional JSONL dataset file; uses held-out test positions from it.",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=50,
        help="Maximum positions to read from --positions-file. Default: 50.",
    )
    parser.add_argument("--strategy", action="append", choices=STRATEGIES)
    parser.add_argument("--qdepth", type=int, default=3)
    parser.add_argument("--tt-size", type=int, default=32768)
    parser.add_argument("--policy-plies", type=int, default=2)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--json", help="Output file for raw measurements and metadata")
    parser.add_argument("--reference-depth", type=int, default=0)
    args = parser.parse_args()
    if args.depth is None:
        args.depth = 64 if args.time_ms is not None else 2
    if args.strategy and args.mode:
        parser.error("Choose --strategy or --mode")
    if args.time_ms is not None and args.time_ms <= 0:
        parser.error("Time must be positive")
    if args.threads is not None and args.threads < 1:
        parser.error("Thread count must be positive")
    if args.max_positions < 1 or args.reference_depth < 0:
        parser.error("Invalid position count or reference depth")
    return args


def neural_status() -> tuple[bool, str | None]:
    """Return whether neural search modes should be benchmarked."""
    try:
        scorer = get_neural_scorer()
    except Exception as exc:  # pragma: no cover - defensive benchmark UX
        return False, f"Could not initialize neural scorer: {exc}"

    if scorer.available:
        return True, None
    return False, scorer.load_error or "Neural scorer is unavailable."


def selected_modes(requested_modes: list[str] | None) -> list[str]:
    if requested_modes:
        return requested_modes
    return SEARCH_MODES[:]


def runnable_modes(modes: Iterable[str]) -> list[str]:
    modes = list(dict.fromkeys(modes))
    needs_neural = any(mode in NEURAL_MODES for mode in modes)
    if not needs_neural:
        return modes

    neural_available, reason = neural_status()
    if neural_available:
        return modes

    print(f"Warning: skipping neural modes because {reason}")
    return [mode for mode in modes if mode not in NEURAL_MODES]


def reset_neural_measurement(mode: str) -> None:
    if mode not in NEURAL_MODES:
        return

    scorer = get_neural_scorer()
    scorer.clear_cache()
    scorer.reset_forward_pass_count()


def run_search(
    *,
    position_name: str,
    fen: str,
    mode: str,
    depth: int,
    time_limit_seconds: float | None,
    run_number: int,
    config: SearchConfig | None = None,
) -> BenchmarkRecord:
    reset_neural_measurement(mode)
    board = chess.Board(fen)
    result = choose_move_with_stats(
        board=board,
        mode=AI_MODE_MINIMAX if mode in STRATEGIES else mode,
        depth=depth,
        time_limit_seconds=time_limit_seconds,
        config=search_config(mode, config),
    )
    if result.stats.policy_error:
        raise RuntimeError(result.stats.policy_error)
    return replace(build_record(position_name, run_number, result), mode=mode)


def search_config(mode: str, config: SearchConfig | None) -> SearchConfig:
    order = mode if mode in STRATEGIES else ("full" if mode in NEURAL_MODES else "classical")
    return replace(config or SearchConfig(), ordering=order)


def build_record(position_name: str, run_number: int, result: SearchResult) -> BenchmarkRecord:
    stats = result.stats
    return BenchmarkRecord(
        position=position_name,
        mode=stats.mode,
        run=run_number,
        requested_depth=stats.requested_depth,
        selected_move=stats.selected_move or "-",
        score=stats.score,
        elapsed_ms=stats.elapsed_ms,
        nodes=stats.nodes,
        leaf_nodes=stats.leaf_nodes,
        cutoffs=stats.cutoffs,
        nodes_per_second=stats.nodes_per_second,
        depth_completed=stats.depth_completed,
        neural_forward_passes=stats.neural_forward_passes,
        timed_out=stats.timed_out,
        qnodes=stats.qnodes,
        tt_hits=stats.tt_hits,
        inference_ms=stats.inference_ms,
        forward_ms=stats.forward_ms,
        cache_hits=stats.cache_hits,
        cache_bytes=stats.cache_bytes,
    )


def run_benchmark(
    *,
    depth: int,
    modes: list[str],
    runs: int,
    time_ms: float | None,
    warmup: bool,
    positions: list[tuple[str, str]],
    config: SearchConfig | None = None,
) -> list[BenchmarkRecord]:
    records = []
    seconds = None if time_ms is None else time_ms / 1000
    for index, (name, fen) in enumerate(positions):
        for run in range(0 if warmup else 1, runs + 1):
            offset = (index + run) % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                record = run_search(
                    position_name=name, fen=fen, mode=mode, depth=depth,
                    time_limit_seconds=seconds, run_number=run, config=config,
                )
                if run:
                    records.append(record)
    return records


def annotate_quality(records: list[BenchmarkRecord], positions: dict[str, str],
                     depth: int) -> list[BenchmarkRecord]:
    """Rescore the chosen move with a common full-window reference outside the timer."""
    best = {}
    values = {}
    annotated = []
    for row in records:
        board = chess.Board(positions[row.position])
        if row.position not in best:
            best[row.position] = choose_move_with_stats(board, AI_MODE_MINIMAX, depth).score
        key = row.position, row.selected_move
        sign = 1 if board.turn else -1
        if key not in values:
            board.push_uci(row.selected_move)
            values[key], _ = minimax(
                board, depth - 1, -float("inf"), float("inf"), board.turn, "classic", None, ply=1,
            )
        loss = sign * (best[row.position] - values[key])
        annotated.append(replace(row, reference_loss=loss))
    return annotated


def environment(neural: bool) -> dict:
    torch = neural_eval.torch
    scorer = get_neural_scorer() if neural else None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"]))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {
        "cpu": cpu_name(), "logical_cpus": os.cpu_count(), "platform": platform.platform(),
        "python": sys.version, "chess": chess.__version__, "numpy": importlib.metadata.version("numpy"),
        "torch": torch.__version__ if torch else None, "threads": torch.get_num_threads() if torch else None,
        "device": str(scorer.device) if scorer else None, "base_commit": commit, "dirty": dirty,
        "model_load_ms": scorer.load_ms if scorer else None,
        "checkpoint_sha256": hashlib.sha256(scorer.checkpoint_path.read_bytes()).hexdigest() if scorer else None,
        "cache_capacity": scorer.cache_size if scorer else None,
    }


def summarize(records: list[BenchmarkRecord]) -> dict[tuple[str, str], SummaryRecord]:
    summaries: dict[tuple[str, str], SummaryRecord] = {}
    grouped: dict[tuple[str, str], list[BenchmarkRecord]] = {}
    for record in records:
        grouped.setdefault((record.position, record.mode), []).append(record)

    for key, group in grouped.items():
        runtimes = [record.elapsed_ms for record in group]
        summaries[key] = SummaryRecord(
            position=key[0],
            mode=key[1],
            runs=len(group),
            runtimes_ms=runtimes,
            mean_ms=statistics.mean(runtimes),
            median_ms=statistics.median(runtimes),
            std_ms=statistics.stdev(runtimes) if len(runtimes) > 1 else 0.0,
            median_nodes=statistics.median(record.nodes for record in group),
            median_leaf_nodes=statistics.median(record.leaf_nodes for record in group),
            median_cutoffs=statistics.median(record.cutoffs for record in group),
            median_neural_forward_passes=statistics.median(
                record.neural_forward_passes for record in group
            ),
            median_depth_completed=statistics.median(record.depth_completed for record in group),
            moves=", ".join(dict.fromkeys(record.selected_move for record in group)),
        )
    return summaries


def print_environment() -> None:
    torch_module = neural_eval.torch
    if torch_module is None:
        torch_version = "not installed"
        inference_device = "unavailable"
        cuda_available = "no"
    else:
        torch_version = torch_module.__version__
        cuda_enabled = torch_module.cuda.is_available()
        inference_device = "cpu"
        cuda_available = "yes" if cuda_enabled else "no"

    print("Benchmark environment")
    print(f"  CPU: {cpu_name()}")
    print(f"  Python: {sys.version.split()[0]}")
    print(f"  Platform: {platform.platform()}")
    print(f"  PyTorch: {torch_version}")
    print(f"  Inference device: {inference_device}")
    print(f"  CUDA available: {cuda_available}")
    print()


def cpu_name() -> str:
    return (
        os.environ.get("PROCESSOR_IDENTIFIER")
        or platform.processor()
        or platform.machine()
        or "Unknown CPU"
    )


def print_run_table(records: list[BenchmarkRecord]) -> None:
    print("Measured runs")
    if not records:
        print("No benchmark rows ran.")
        return

    headers = [
        "position",
        "mode",
        "run",
        "depth",
        "move",
        "score",
        "elapsed_ms",
        "nodes",
        "leaf_nodes",
        "cutoffs",
        "nodes/sec",
        "neural_calls",
        "inference_ms",
        "reference_loss",
        "depth_done",
        "timed_out",
    ]
    rows = [
        {
            "position": record.position,
            "mode": record.mode,
            "run": str(record.run),
            "depth": str(record.requested_depth),
            "move": record.selected_move,
            "score": format_number(record.score),
            "elapsed_ms": f"{record.elapsed_ms:.1f}",
            "nodes": str(record.nodes),
            "leaf_nodes": str(record.leaf_nodes),
            "cutoffs": str(record.cutoffs),
            "nodes/sec": f"{record.nodes_per_second:.0f}",
            "neural_calls": str(record.neural_forward_passes),
            "inference_ms": f"{record.inference_ms:.2f}",
            "reference_loss": format_number(record.reference_loss),
            "depth_done": str(record.depth_completed),
            "timed_out": "yes" if record.timed_out else "no",
        }
        for record in records
    ]
    print_table(headers, rows)
    print()


def print_summary_table(summaries: dict[tuple[str, str], SummaryRecord]) -> None:
    print("Summary by position and mode")
    if not summaries:
        print("No summary rows.")
        return

    headers = [
        "position",
        "mode",
        "runs",
        "runtimes_ms",
        "mean_ms",
        "median_ms",
        "std_ms",
        "median_nodes",
        "median_leafs",
        "median_cutoffs",
        "median_neural_calls",
        "median_depth",
        "moves",
    ]
    rows = []
    for summary in summaries.values():
        rows.append(
            {
                "position": summary.position,
                "mode": summary.mode,
                "runs": str(summary.runs),
                "runtimes_ms": ", ".join(f"{runtime:.1f}" for runtime in summary.runtimes_ms),
                "mean_ms": f"{summary.mean_ms:.1f}",
                "median_ms": f"{summary.median_ms:.1f}",
                "std_ms": f"{summary.std_ms:.1f}",
                "median_nodes": format_number(summary.median_nodes),
                "median_leafs": format_number(summary.median_leaf_nodes),
                "median_cutoffs": format_number(summary.median_cutoffs),
                "median_neural_calls": format_number(summary.median_neural_forward_passes),
                "median_depth": format_number(summary.median_depth_completed),
                "moves": summary.moves,
            }
        )
    print_table(headers, rows)
    print()


def print_policy_comparison(summaries: dict[tuple[str, str], SummaryRecord]) -> None:
    comparison_rows = []
    node_reductions = []
    runtime_changes = []

    for position_name in sorted({position for position, _mode in summaries}):
        baseline = summaries.get((position_name, AI_MODE_MINIMAX))
        ordered = summaries.get((position_name, AI_MODE_MINIMAX_POLICY_ORDERED))
        if baseline is None or ordered is None or baseline.median_nodes == 0:
            continue

        node_reduction = (
            (baseline.median_nodes - ordered.median_nodes) / baseline.median_nodes * 100.0
        )
        runtime_change = (
            (ordered.median_ms - baseline.median_ms) / baseline.median_ms * 100.0
            if baseline.median_ms > 0
            else 0.0
        )
        node_reductions.append(node_reduction)
        runtime_changes.append(runtime_change)
        comparison_rows.append(
            {
                "position": position_name,
                "minimax_nodes": format_number(baseline.median_nodes),
                "ordered_nodes": format_number(ordered.median_nodes),
                "node_reduction_%": f"{node_reduction:.1f}",
                "minimax_ms": f"{baseline.median_ms:.1f}",
                "ordered_ms": f"{ordered.median_ms:.1f}",
                "runtime_change_%": f"{runtime_change:.1f}",
                "ordered_neural_calls": format_number(ordered.median_neural_forward_passes),
            }
        )

    if not comparison_rows:
        return

    print("Minimax vs Neural-Ordered Minimax")
    print_table(
        [
            "position",
            "minimax_nodes",
            "ordered_nodes",
            "node_reduction_%",
            "minimax_ms",
            "ordered_ms",
            "runtime_change_%",
            "ordered_neural_calls",
        ],
        comparison_rows,
    )
    print()
    print(
        "Aggregate node reduction: "
        f"mean {statistics.mean(node_reductions):.1f}%, "
        f"median {statistics.median(node_reductions):.1f}%, "
        f"min {min(node_reductions):.1f}%, "
        f"max {max(node_reductions):.1f}%"
    )
    print(
        "Aggregate runtime change: "
        f"mean {statistics.mean(runtime_changes):.1f}%, "
        f"median {statistics.median(runtime_changes):.1f}%, "
        f"min {min(runtime_changes):.1f}%, "
        f"max {max(runtime_changes):.1f}%"
    )
    print()


def print_determinism_checks(records: list[BenchmarkRecord], time_ms: float | None) -> None:
    if time_ms is not None:
        return

    grouped: dict[tuple[str, str], list[BenchmarkRecord]] = {}
    for record in records:
        grouped.setdefault((record.position, record.mode), []).append(record)

    if all(len(group) < 2 for group in grouped.values()):
        return
    warnings = []
    for (position, mode), group in grouped.items():
        if any(record.timed_out for record in group):
            continue
        node_counts = {record.nodes for record in group}
        cutoff_counts = {record.cutoffs for record in group}
        if len(node_counts) > 1 or len(cutoff_counts) > 1:
            warnings.append(
                f"{position} / {mode}: nodes={sorted(node_counts)}, cutoffs={sorted(cutoff_counts)}"
            )

    if warnings:
        print("Determinism warnings")
        for warning in warnings:
            print(f"  {warning}")
    else:
        print("Determinism checks: fixed-depth node and cutoff counts were repeatable.")
    print()


def print_result_consistency(records: list[BenchmarkRecord], time_ms: float | None) -> None:
    if time_ms is not None:
        return

    grouped: dict[tuple[str, str], list[BenchmarkRecord]] = {}
    for record in records:
        grouped.setdefault((record.position, record.mode), []).append(record)

    if not {AI_MODE_MINIMAX, AI_MODE_MINIMAX_POLICY_ORDERED}.issubset({r.mode for r in records}):
        return
    notes = []
    for position_name in sorted({record.position for record in records}):
        baseline = grouped.get((position_name, AI_MODE_MINIMAX))
        ordered = grouped.get((position_name, AI_MODE_MINIMAX_POLICY_ORDERED))
        if not baseline or not ordered:
            continue
        if any(record.timed_out for record in baseline + ordered):
            continue

        baseline_depths = {record.depth_completed for record in baseline}
        ordered_depths = {record.depth_completed for record in ordered}
        baseline_scores = {record.score for record in baseline}
        ordered_scores = {record.score for record in ordered}
        baseline_moves = {record.selected_move for record in baseline}
        ordered_moves = {record.selected_move for record in ordered}

        if baseline_depths == ordered_depths and baseline_scores != ordered_scores:
            notes.append(
                f"Issue: {position_name} reached the same depth but scores differed "
                f"({sorted(baseline_scores)} vs {sorted(ordered_scores)})."
            )
        elif baseline_scores == ordered_scores and baseline_moves != ordered_moves:
            notes.append(
                f"Note: {position_name} returned equal score(s) with different move tie-breaks "
                f"({sorted(baseline_moves)} vs {sorted(ordered_moves)})."
            )

    if notes:
        print("Result consistency notes")
        for note in notes:
            print(f"  {note}")
    else:
        print("Result consistency: no fixed-depth score differences detected.")
    print()


def print_table(headers: list[str], rows: list[dict[str, str]]) -> None:
    widths = {
        header: max(len(header), *(len(row[header]) for row in rows))
        for header in headers
    }

    print(" | ".join(header.ljust(widths[header]) for header in headers))
    print("-+-".join("-" * widths[header] for header in headers))
    for row in rows:
        print(" | ".join(row[header].ljust(widths[header]) for header in headers))


def format_number(value: float | int | None) -> str:
    if value is None:
        return "-"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}"


def load_positions(path: str | None, max_positions: int) -> list[tuple[str, str]]:
    if path is None:
        return BENCHMARK_POSITIONS[:max_positions]

    positions = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("split") != "test":
                continue
            fen = record.get("fen")
            if not isinstance(fen, str):
                continue
            board = chess.Board(fen)
            if not board.is_valid() or board.is_game_over():
                raise ValueError(f"Invalid or terminal benchmark position: {fen}")
            positions.append((record.get("name", f"heldout-{len(positions) + 1}"), fen))
            if len(positions) >= max_positions:
                break
    if not positions:
        raise SystemExit(f"No test-split positions found in {path}.")
    if len(dict(positions)) != len(positions):
        raise ValueError("Position names must be unique for reporting")
    return positions


def main() -> None:
    args = parse_args()
    if args.runs < 1:
        raise SystemExit("--runs must be at least 1.")
    if args.depth < 1:
        raise SystemExit("--depth must be at least 1.")

    if args.threads and neural_eval.torch:
        neural_eval.torch.set_num_threads(args.threads)
    modes = runnable_modes(args.strategy or selected_modes(args.mode))
    if not modes or (args.strategy and set(modes) != set(args.strategy)):
        raise SystemExit("Requested strategy unavailable")
    positions = load_positions(args.positions_file, args.max_positions)
    print_environment()
    print(f"Requested depth: {args.depth}")
    print(f"Measured runs per position: {args.runs}")
    print(f"Warm-up run: {'no' if args.no_warmup else 'yes'}")
    print(f"Time limit: {'none' if args.time_ms is None else f'{args.time_ms:.0f} ms'}")
    print(f"Modes: {', '.join(modes) if modes else 'none'}")
    print(f"Positions: {len(positions)}")
    print()

    records = run_benchmark(
        depth=args.depth,
        modes=modes,
        runs=args.runs,
        time_ms=args.time_ms,
        warmup=not args.no_warmup,
        positions=positions,
        config=SearchConfig(qdepth=args.qdepth, tt_size=args.tt_size, policy_plies=args.policy_plies),
    )
    if args.reference_depth:
        records = annotate_quality(records, dict(positions), args.reference_depth)
    if args.json:
        payload = {
            "environment": environment(bool(NEURAL_MODES.intersection(modes))),
            "experiment": "fixed_time" if args.time_ms is not None else "fixed_depth",
            "settings": vars(args), "positions": dict(positions),
            "records": [asdict(row) for row in records],
        }
        output = Path(args.json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summaries = summarize(records)
    print_run_table(records)
    print_summary_table(summaries)
    print_policy_comparison(summaries)
    print_determinism_checks(records, args.time_ms)
    if args.strategy and args.time_ms is None:
        for name, _ in positions:
            if len({row.score for row in records if row.position == name}) != 1:
                raise SystemExit(f"Score mismatch for {name}")
    elif not args.strategy:
        print_result_consistency(records, args.time_ms)


if __name__ == "__main__":
    main()
