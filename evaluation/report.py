"""Render the repository's example JSON results using Matplotlib."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {
    "natural": "#788598", "classical": "#094776", "full": "#ba521a",
    "root": "#007c70", "first": "#7a60ab", "adaptive": "#4284a2", "hybrid": "#976441",
}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fixed_summary(data: dict) -> dict:
    summary = {}
    for mode in data["settings"]["strategy"]:
        rows = [r for r in data["records"] if r["mode"] == mode]
        groups = [[r for r in rows if r["position"] == name] for name in data["positions"]]
        summary[mode] = {
            key: sum(median(row[key] for row in group) for group in groups)
            for key in ("nodes", "elapsed_ms", "inference_ms", "neural_forward_passes",
                        "forward_ms", "cache_hits", "tt_hits")
        }
    return summary


def style(axis, title: str) -> None:
    axis.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=14)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, pad=6)
    axis.set_axisbelow(True)


def plot_search(folder: Path, output: Path) -> None:
    data = read(folder / "depth3.json")
    summary = fixed_summary(data)
    print(json.dumps(summary, indent=2))
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for axis, key, label in zip(axes, ("nodes", "elapsed_ms", "inference_ms"),
                                ("Nodes searched", "Search time (ms)", "Policy scoring (ms)")):
        values = [row[key] for row in summary.values()]
        bars = axis.barh(list(summary), values, color=[COLORS[m] for m in summary], height=0.65)
        axis.bar_label(bars, labels=[f"{v:,.0f}" if v >= 10 else f"{v:.1f}" for v in values], padding=5)
        axis.set_xlim(0, max(values) * 1.45)
        axis.invert_yaxis()
        axis.set_xticks([])
        style(axis, label)
    figure.suptitle("Depth 3   /   Sum of per-position medians", fontsize=15, fontweight="bold")
    figure.savefig(output / "search.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 3.6), layout="constrained")
    for path in sorted(folder.glob("time*.json"), key=lambda p: int(p.stem[4:])):
        timed = read(path)
        ms = timed["settings"]["time_ms"]
        modes = timed["settings"]["strategy"]
        for index, mode in enumerate(modes):
            rows = [r for r in timed["records"] if r["mode"] == mode]
            depth = mean(row["depth_completed"] for row in rows)
            x = (250, 1000, 5000).index(ms)
            axis.bar(x + (index - 1.5) * .2, depth, width=.18, color=COLORS[mode],
                     label=mode if x == 0 else None)
            print(ms, mode, depth, [row["reference_loss"] for row in rows])
    style(axis, "Mean completed depth (plies)")
    axis.set_xticks([0, 1, 2], ["250 ms", "1 second", "5 seconds"])
    axis.grid(axis="y", alpha=.25)
    axis.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.5, -0.28))
    figure.savefig(output / "depth.png", dpi=150)
    plt.close(figure)


def plot_matches(folder: Path, output: Path) -> None:
    results = read(folder / "matches.json")["summary"]
    figure, axis = plt.subplots(figsize=(8, 2.6), layout="constrained")
    left = [0] * len(results)
    for key, color in (("wins", "#007c70"), ("draws", "#68798b"), ("losses", "#ba521a")):
        values = [row[key] for row in results.values()]
        bars = axis.barh(list(results), values, left=left, color=color, label=key, height=.64)
        axis.bar_label(bars, labels=[str(v) if v else "" for v in values],
                       label_type="center", color="white", fontweight="bold")
        left = [x + y for x, y in zip(left, values)]
    axis.set_xticks([])
    style(axis, "Games against classical ordering")
    axis.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.5, 0))
    figure.savefig(output / "matches.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--output", type=Path, default=Path("assets"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_search(args.results, args.output)
    if (args.results / "matches.json").exists():
        plot_matches(args.results, args.output)
