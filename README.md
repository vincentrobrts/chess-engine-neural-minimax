# Chess Engine v2

**Python · PyTorch · Pygame · Alpha-Beta Search**

A chess engine I built to explore the intersection of traditional search algorithms and machine learning. I wanted to see whether a neural network trained to predict strong chess moves could improve the efficiency of classical alpha-beta search.

The project includes a playable chess interface, a custom-trained neural network, search optimizations, and a benchmarking framework for comparing different approaches.

![Chess Engine Gameplay](assets/gameplay.png)

## Features

- **Chess AI:** Iterative-deepening minimax with alpha-beta pruning, transposition tables, quiescence search, and move-ordering heuristics.
- **Neural Network:** A 2.25-million-parameter residual CNN trained on 250,000 Stockfish-evaluated chess positions using PyTorch.
- **Search Strategies:** Seven configurable move-ordering approaches, including classical, neural-assisted, and hybrid methods.
- **Playable Interface:** A Pygame application with opening-book support, chess clocks, move history, and multiple AI modes.
- **Evaluation:** Reproducible benchmarks, 220 automated engine-vs-engine games, and external playing-strength testing against Stockfish 19.

## Performance

The main goal was to determine whether neural-assisted move ordering could outperform traditional chess search heuristics.

I compared several search strategies using the same evaluation function, search depth, and benchmark positions.

| Search Strategy | Nodes Searched | Total Runtime |
|---|---:|---:|
| Natural Move Ordering | 516,000 | 36.73 s |
| Classical Heuristics | 68,227 | 4.90 s |
| Full Neural Ordering | 78,721 | 8.59 s |
| Root-Only Neural Ordering | 66,554 | 4.55 s |

*Results across 16 positions at depth 3, using two measured CPU runs after warm-up. All strategies used the same quiescence search and transposition table.*

**Classical move-ordering optimizations reduced aggregate search runtime by 86.6% compared with natural move ordering.**

The neural network produced more mixed results. Applying it throughout the search introduced enough inference overhead to make the engine slower. Restricting neural inference to the root position reduced aggregate runtime by 7.1% compared with optimized classical search, although the improvement was not consistent across individual positions.

I also evaluated the strategies across 220 automated chess games. These experiments did not establish a clear playing-strength advantage for neural-assisted search.

The main takeaway was that reducing the number of positions searched doesn't necessarily make an engine faster. The computational cost of neural inference must be considered alongside the pruning improvements it provides.

[Detailed Benchmarks and Results](docs/RESULTS.md)

### Playing Strength

To measure how well the engine plays against an independent opponent, I tested the optimized classical engine against Stockfish 19 at several strength-limited settings.

| Stockfish UCI Elo | Wins | Draws | Losses | Score |
|---|---:|---:|---:|---:|
| 1350 | 15 | 5 | 0 | 87.5% |
| 1600 | 6 | 0 | 14 | 30.0% |
| 1900 | 2 | 0 | 18 | 10.0% |
| **Total** | **23** | **5** | **32** | **42.5%** |

Across 60 games at 250 ms per move, the engine achieved a **preliminary estimated playing strength of 1,540 Stockfish-calibrated Elo**, with a 95% opening-bootstrap interval of **1,473–1,605**.

The experiment used paired openings with reversed colors and a logistic Elo estimator. Soft time budgets were used, and timing overruns were recorded rather than treated as forfeits.

This rating is specific to Stockfish 19's `UCI_Elo` scale and the testing conditions. It is not directly comparable to official FIDE, USCF, or online chess ratings, and the interval does not account for all calibration or timing uncertainty.

## System Architecture

The engine combines traditional chess search with an optional neural network that prioritizes promising moves.

```mermaid
flowchart LR
    A["Chess Interface"] --> B{"Opening Book?"}
    B -->|Yes| C["Book Move"]
    B -->|No| D["Alpha-Beta Search"]
    D --> E["Move Ordering"]
    E --> F["Classical Heuristics"]
    E -.-> G["Neural Policy"]
    D --> H["Quiescence + Transposition Table"]
```

The engine uses `python-chess` for legal move generation and game rules. I implemented the search algorithm, position evaluation, move-ordering heuristics, and neural integration as separate components so that different strategies could be evaluated under consistent conditions.

The neural network predicts promising moves rather than directly evaluating board positions. Its predictions are used to influence the order in which alpha-beta search explores legal moves.

[Architecture Documentation](docs/ARCHITECTURE.md) · [Search Strategies](docs/AI_MODES.md)

## Neural Network

The move-policy network was trained from scratch using a sample of the Lichess Stockfish evaluation database.

| Component | Implementation |
|---|---|
| Framework | PyTorch |
| Architecture | Residual Convolutional Neural Network |
| Parameters | 2.25 million |
| Input | 18 × 8 × 8 board representation |
| Output | 1,968 move classes |
| Training Dataset | 250,000 evaluated positions |
| Test Accuracy (Top-1) | 23.57% |

The model produces move logits, with legal-move masking used to exclude invalid moves during inference.

Rather than assuming the neural model would improve the engine, I compared its predictions against classical move-ordering heuristics to understand when the additional computation was worthwhile.

[Training Details](docs/TRAINING.md) · [Model Card](models/MODEL_CARD.md)

## Installation

Requires Python 3.12.

Clone the repository:

```bash
git clone https://github.com/vincentrobrts/chess-engine-neural-minimax.git
cd chess-engine-neural-minimax
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it using PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and launch the game:

```bash
python -m pip install -r requirements.txt
python main.py
```

The interface allows you to play as White or Black, switch between AI strategies, and play against the engine using standard chess rules.

## Testing and Benchmarking

Run the automated test suite:

```bash
python -m unittest discover -s tests -v
```

Compare classical and neural move ordering:

```bash
python benchmark.py --depth 3 --runs 2 --strategy classical --strategy full --strategy root
```

The repository also includes an automated tournament framework, benchmark datasets, and GitHub Actions checks.

The external Stockfish rating experiment uses a separate gauntlet runner with paired openings, JSON results, and PGN exports. Reproduction details are documented in the experimental results report.

[Experimental Results](docs/RESULTS.md)

## Limitations and Future Work

While classical move-ordering improvements produced substantial speedups, the neural model has not demonstrated a consistent search-speed or playing-strength advantage over optimized classical heuristics.

The fixed-depth benchmark uses a relatively small position suite, and the tournament experiments involve short time controls. The preliminary Stockfish-calibrated rating also depends on the opponent's strength-limiting implementation, hardware, and timing conditions.

Possible future improvements include neural model compression, faster inference, stronger position evaluation, and larger independent playing-strength experiments.

## License

This project is licensed under the [MIT License](LICENSE).

Chess opening data and Stockfish evaluation data are sourced from Lichess under CC0. Chess piece images are attributed to Colin M. L. Burnett under CC BY-SA 3.0.

See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for additional information.
