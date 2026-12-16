# Chess Engine v2

**Python · PyTorch · Pygame · Alpha-Beta Search**

A chess engine I built to explore the intersection of traditional search algorithms and machine learning. I wanted to see whether a neural network trained to predict strong chess moves could improve the efficiency of classical alpha-beta search.

The project includes a playable chess interface, a custom-trained neural network, several search optimizations, and a benchmarking framework for comparing different approaches.

![Chess Engine Gameplay](assets/gameplay.png)

## Features

- **Chess AI:** Iterative-deepening minimax with alpha-beta pruning, transposition tables, quiescence search, and move-ordering heuristics.
- **Neural Network:** A 2.25-million-parameter residual CNN trained on 250,000 Stockfish-evaluated chess positions using PyTorch.
- **Multiple AI Strategies:** Seven configurable move-ordering strategies, including classical, neural-assisted, and hybrid approaches.
- **Playable Interface:** A Pygame chess application with an opening book, chess clocks, move history, and multiple difficulty modes.
- **Performance Evaluation:** Automated benchmarks, 220 simulated engine games, and 37 regression tests.

## Performance

One of the main goals was to determine whether neural-assisted move ordering could outperform traditional chess search heuristics.

I compared several strategies using the same evaluation function, search depth, and benchmark positions.

| Search Strategy | Nodes Searched | Total Runtime |
|---|---:|---:|
| Natural Move Ordering | 516,000 | 36.73s |
| Classical Heuristics | 68,227 | 4.90s |
| Full Neural Ordering | 78,721 | 8.59s |
| Root-Only Neural Ordering | 66,554 | 4.55s |

*Results from 16 positions at depth 3, using two measured CPU runs after warm-up. All strategies used the same quiescence search and transposition table.*

**Classical move-ordering optimizations reduced search runtime by 86.6% compared with natural move ordering.**

The neural network produced more mixed results. Applying it throughout the search introduced enough inference overhead to make the engine slower. Restricting neural inference to the root position reduced aggregate runtime by 7.1% compared with optimized classical search, although the improvement was not consistent across positions.

I also evaluated the strategies across 220 automated chess games. The results did not establish a clear playing-strength advantage for neural-assisted search.

The biggest lesson was that reducing the number of positions searched doesn't necessarily make an engine faster. The cost of evaluating the neural network matters just as much as the search efficiency it provides.

[Detailed Benchmarks and Results](docs/RESULTS.md)

## System Architecture

The engine combines a traditional chess search algorithm with an optional neural network for move ordering.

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

The chess engine uses `python-chess` for legal move generation and game rules. I implemented the search, evaluation, move ordering, and neural integration separately so that different strategies could be tested under the same conditions.

The neural network predicts promising moves rather than directly evaluating board positions. Its predictions are used to prioritize which moves alpha-beta search explores first.

[Architecture Documentation](docs/ARCHITECTURE.md) · [Search Strategies](docs/AI_MODES.md)

## Neural Network

The move-policy network was trained from scratch using a sample of the Lichess Stockfish evaluation database.

| Component | Implementation |
|---|---|
| Framework | PyTorch |
| Architecture | Residual Convolutional Neural Network |
| Parameters | 2.25 million |
| Input | 18 × 8 × 8 board representation |
| Output | 1,968 possible chess moves |
| Training Dataset | 250,000 evaluated positions |
| Test Accuracy (Top-1) | 23.57% |

The model uses legal-move masking to filter out invalid moves and produces move scores that can guide the search algorithm.

Rather than assuming that the neural model would improve performance, I compared its predictions against classical move-ordering heuristics to understand when the additional computation was worthwhile.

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

Additional experiments and reproduction instructions are available in [Experimental Results](docs/RESULTS.md).

## Limitations and Future Work

While the classical search improvements produced substantial speedups, the neural model has not demonstrated a consistent performance or playing-strength advantage.

The current experiments use a relatively small position suite and short tournament time controls. Larger evaluations and comparisons against established chess engines would help determine whether selective neural inference provides a meaningful competitive advantage.

Possible future improvements include model compression, faster inference, stronger evaluation functions, and additional search optimizations.

## License

This project is licensed under the [MIT License](LICENSE).

Chess opening data and Stockfish evaluation data are sourced from Lichess under CC0. Chess piece images are attributed to Colin M. L. Burnett under CC BY-SA 3.0.

See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for additional information.
