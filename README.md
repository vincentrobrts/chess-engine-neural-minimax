# Chess Engine v2

A playable Python chess engine and a controlled experiment in alpha-beta search. Can a self-trained PyTorch policy help the engine find good moves faster than classical move ordering?

![Pygame after 1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5, with White's knight selected](assets/gameplay.png)

```mermaid
flowchart LR
    UI[Pygame] --> Game[Board, clock and opening book]
    Game -->|Book miss| Worker[Search worker]
    Worker --> Search[Iterative alpha-beta]
    Bench[Benchmarks and paired games] --> Search
    Search --> Order[Move ordering]
    Order --> Classical[PV, captures, killers, history]
    Order --> Policy[Optional legal policy logits]
    Search --> TT[Transposition table]
    Search --> Q[Quiescence]
    Q --> Eval[Material and piece-square tables]
```

## What the experiment found

At depth 3, all seven ordering strategies returned identical scores on 16 test positions. The table sums each position's median from two measured CPU runs after warm-up. All strategies used the same quiescence search, transposition table and classical evaluation. [Methodology and raw results](docs/RESULTS.md)

| Ordering | Nodes | Search time | Policy calls |
|---|---:|---:|---:|
| Natural move order | 516,000 | 36.73 s | 0 |
| Classical heuristics | 68,227 | 4.90 s | 0 |
| Full policy | 78,721 | 8.59 s | 2,280 |
| Root-only policy | 66,554 | 4.55 s | 16 |

**Classical ordering cut total search time by 86.6% versus natural order.** Full policy took 75.1% longer than classical. Root-only reduced the total by 7.1% but finished faster on just 7 of 16 positions. In a 200-game pilot at 30 ms per move, full and root-only scored 51% and 49.5% against classical. Both paired uncertainty intervals included 50%. Classical remains the default.

## Install and play

Use Python 3.12 in a virtual environment. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell after the first command.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python main.py
```

Choose White or Black. The board faces your side. Click a piece, then a highlighted destination. For promotion press Q, R, B or N, or Escape to cancel. Each player starts with ten minutes. Scroll over the move history to review earlier moves. Use the sidebar to switch modes between searches.

- **Minimax** (`minimax`, default) uses classical heuristics.
- **Neural-Ordered Minimax** (`minimax_policy_ordered`) ranks legal moves with the included checkpoint.
- **Random** (`random`) samples a legal move.
- **Policy Proxy** (`minimax_nn`) and **Hybrid Proxy** (`minimax_hybrid`) are experimental leaf evaluations.

Every mode can follow one randomly selected matching opening line until deviation or exhaustion. The screenshot shows the actual Pygame renderer after three human moves and three book replies captured through SDL's headless driver.

## Verify the engine

```bash
python -m unittest discover -s tests -v
python -m compileall -q ai.py benchmark.py constants.py game.py main.py neural_eval.py opening_book.py ui.py engine evaluation benchmarks policy training tests
```

The [CPU workflow](.github/workflows/ci.yml) exercises the checkpoint, game flow, special moves, search invariants, benchmarks and a paired match without fetching training data.

## Search and training

Alpha-beta skips branches once a reply proves that further exploration cannot improve the parent decision. Good ordering exposes those replies earlier. Neural inference adds work at every queried position, so even a smaller tree can take longer. Selective strategies restrict calls to the root, a prefix of the tree, or positions with enough depth and branching. [Architecture](docs/ARCHITECTURE.md) · [AI modes](docs/AI_MODES.md)

The 2.25-million-parameter policy learned to predict the first move of Stockfish principal variations on a 250,000-position Lichess sample. The original test run recorded 23.57% top-1 legal accuracy. The network emits move logits. Classical evaluation supplies position scores in the ordering experiments. Install `requirements-train.txt` to reproduce the training pipeline. [Training](docs/TRAINING.md) · [Model card](models/MODEL_CARD.md)

## Run headless experiments

```bash
python benchmark.py --depth 3 --runs 2 --strategy natural --strategy classical --strategy root --positions-file benchmarks/positions.jsonl --json depth.json
python benchmark.py --time-ms 1000 --runs 1 --strategy classical --strategy full --reference-depth 3 --json timed.json
python -m evaluation.tournament --pairs 2 --time-ms 100 --json matches.json
```

The original `--mode minimax --mode minimax_policy_ordered` interface is supported. For the original ordering and a static horizon use `--strategy natural --qdepth 0 --tt-size 0`. Reproduction commands for all charts and measured configurations are in [Results](docs/RESULTS.md).

## Limitations

The suite is small and wall-clock results vary with hardware and scheduling. The timed move-quality reference is the engine's own depth-3 search. The match pilot uses very short clocks and a draw cap. Playing strength against external engines and calibrated Elo remain unmeasured. The raw training database stays outside the repository.

## License and Third-Party Assets

The original source code and documentation in this repository are licensed
under the MIT License. See [LICENSE](LICENSE).

Third-party assets retain their original licenses:

- Chess opening data in `openings/` comes from
  `lichess-org/chess-openings` and is released under CC0.
- The Lichess Stockfish evaluation data used to train the included policy
  checkpoint is released under CC0. Raw training data is not redistributed.
- Chess piece images in `pieces/` are attributed to Colin M.L. Burnett's
  Wikimedia Commons chess-piece set and licensed under CC BY-SA 3.0.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and
license details.
