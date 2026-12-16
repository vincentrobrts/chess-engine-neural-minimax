# Chess Engine v2

**Python · PyTorch · Pygame · Alpha-beta search**

I built a playable chess engine and trained a neural network to rank its moves. The part I wanted to investigate was whether learned move ordering could actually make alpha-beta search more efficient than traditional chess heuristics.

![Chess engine gameplay: Italian Game position in the Pygame interface](assets/gameplay.png)

## What I built

- **Chess engine:** iterative-deepening alpha-beta search with quiescence search, transposition tables, and move-ordering heuristics. `python-chess` handles legal moves and game rules.
- **Neural policy:** a 2.25M-parameter residual CNN trained on 250,000 Stockfish-evaluated positions. It predicts move preferences; it does **not** replace the engine's position evaluator.
- **Evaluation tools:** seven ordering strategies, reproducible CPU benchmarks, 37 regression tests, and 220 automated games across two tournament pilots.

## Results

The biggest improvement came from **classical move ordering**, not from running the neural network everywhere.

| Move ordering | Nodes searched | Total search time |
| --- | ---: | ---: |
| Natural order | 516,000 | 36.73 s |
| Classical heuristics | 68,227 | **4.90 s** |
| Full neural policy | 78,721 | 8.59 s |
| Root-only neural policy | 66,554 | 4.55 s |

These are sums of per-position medians across **16 test positions at depth 3**, with two measured CPU runs after warm-up. All four strategies used the same evaluator, quiescence search, and transposition table, and returned identical search scores.

Classical heuristics cut search time by **86.6%** compared with natural move order. Full neural ordering was **75.1% slower** than optimized classical ordering because inference overhead outweighed the search savings. Root-only neural ordering was 7.1% faster in the aggregate, but faster on only 7 of 16 positions—too inconsistent to call a reliable speedup.

I also tested the engine in paired games. Neither neural strategy demonstrated a clear playing-strength advantage over classical ordering at the short time controls used. That tradeoff is the main takeaway: **searching fewer positions doesn't necessarily mean searching faster or playing stronger.**

[Full methodology, raw results, and charts](docs/RESULTS.md)

## How it works

An opening book handles known lines first. Otherwise, iterative-deepening alpha-beta search chooses a move. Classical heuristics order candidate moves; the trained PyTorch policy can optionally help with that ordering.

```mermaid
flowchart LR
    A["Chess game / Pygame"] --> B["Iterative-deepening alpha-beta"]
    B --> C["Move ordering"]
    C --> D["Classical heuristics"]
    C -.->|optional| E["Trained PyTorch policy"]
    B --> F["Quiescence search"]
    B --> G["Transposition table"]
```

The neural network ranks **legal moves**, while the classical evaluator scores resulting positions. Keeping those responsibilities separate lets me compare move-ordering strategies without changing the evaluation function.

[Architecture details](docs/ARCHITECTURE.md) · [AI modes](docs/AI_MODES.md) · [Model card](models/MODEL_CARD.md)

## Run it locally

Use Python 3.12 and install the runtime dependencies:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python main.py
```

Activate the virtual environment before installing (`.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux).

Choose White or Black and play against the engine. The default mode uses classical search; the sidebar also lets you try neural-assisted and experimental modes. The board supports clocks, opening-book play, promotion choices, and move history.

## Tests and benchmarks

```bash
python -m unittest discover -s tests -v
python benchmark.py --positions-file benchmarks/positions.jsonl --depth 3 --runs 2 --strategy natural --strategy classical --strategy full --strategy root
```

The repository includes a [CPU GitHub Actions workflow](.github/workflows/ci.yml), a [training pipeline](docs/TRAINING.md), and [commands to reproduce the reported experiments](docs/RESULTS.md).

## Limitations

This isn't a Stockfish competitor. The benchmark suite is small, the match pilots use short clocks, and I haven't measured a calibrated Elo or a general neural playing-strength improvement. The reported timing results are machine-dependent. I kept those limitations alongside the results rather than treating the neural approach as an automatic improvement.

## License and attribution

Original code and documentation are available under the [MIT License](LICENSE). Chess openings and Lichess Stockfish evaluations are CC0; the chess-piece images are based on Colin M. L. Burnett's CC BY-SA 3.0 set. The raw training dataset is not included.

See [third-party notices](THIRD_PARTY_NOTICES.md) for the full source and license details.
