# Engine architecture

## One owner for the live game

The Pygame thread owns the board, clocks, SAN history and opening selection. On an AI turn it chooses one matching TSV line and uses the next move while the recorded SAN prefix agrees. Exhaustion, deviation or an invalid token disables the book for that game. Both the synchronous game API and the threaded path use `ChessGame.opening_move()`.

The worker receives a full-stack board copy, a preselected book move if available, mode, depth, budget and cancellation event. It publishes a result through the existing dictionary interface. After the thread exits, the UI compares the starting FEN, move stack, current FEN, mode revision, depth and human color. It rechecks legality and charges elapsed clock time before recording SAN. Closing the window or ending the game cancels work. Exceptions, missing moves and illegal results produce a log and a retry prompt. Selecting a mode retries the turn.

Search uses cooperative deadlines. A call into PyTorch can outlast the deadline. The search reserves the lesser of 50 ms and 5% of the budget, keeps the last complete iteration, and marks a legal first-move fallback with depth zero and a missing score if time runs out earlier. Cancellation returns no move. Every recursive push has a matching pop in a finally block.

## Search contract

White maximizes and Black minimizes. Material and piece-square tables give scores in pawn hundredths. The king switches tables in low material. Mate scores start at ±100,000 and move toward zero by one per ply to prefer quicker wins and delay losses. The public board evaluator scores mate at the root. The search checks `board.outcome(claim_draw=False)` before using any table or static score. Stalemate, insufficient material, fivefold repetition and 150 halfmoves produce zero, with checkmate taking precedence. Play continues through claimable draws. A bare FEN carries the halfmove clock but cannot restore prior repetitions.

Alpha-beta tracks the best guaranteed scores for both players. Once a reply makes a branch irrelevant to the parent decision, the search can skip its siblings. Ordering the likely refutation first increases the opportunity for this cutoff. Equal scores can therefore select different tied moves. Iterative deepening supplies a previous principal variation. Classical ordering promotes that line or the table move, ranks captures by victim and attacker with a promotion bonus, then tries two quiet killers per ply and quiet history weighted by squared cutoff depth. All heuristics reset per search.

At nominal depth zero the engine extends legal captures and promotions up to three plies by default. Static evaluation is an option only outside check during the extension. Checked nodes generate every evasion, including quiet blocks and king moves. At the cap the engine allows one last evasion layer, then scores the resulting positions statically after testing terminals. A countercheck can still reach this hard boundary. Setting `qdepth=0` restores a static horizon. All strategies share the same tactical ordering here.

## Transposition safety

The table stores positive-depth nodes only. Each slot contains a verified key, remaining depth, best move, normalized score and bound. Equal or deeper entries replace a slot. A shallower collision loses. A different-depth match supplies an ordering hint. Only equal-depth exact scores or bounds proving a cutoff bypass search. Scores outside the original window are upper or lower bounds. Mate scores are stored relative to the node and converted back to the current root ply on lookup.

The key uses public bitboards, side, castling rights, en-passant target and halfmove clock. Five visits require four cycles of at least four reversible plies each in standard chess. When the halfmove clock plus remaining depth, tactical extension and last evasion can reach 16, the key also retains the reversible suffix and its starting position. This conservative rule sacrifices hits to preserve draw outcomes. Each search creates its own table, so evaluator and horizon settings cannot leak between searches.

## Policy boundary

The residual network ranks moves over a fixed 1,968-entry vocabulary. The scorer retains legal logits and preserves unscored legal moves at the end. The LRU holds at most 2,048 float32 vectors, about 15.4 MiB of payload plus object overhead. The key includes the raw en-passant square because the encoder uses it even when no capture is legal. Input planes omit clocks and history. The score cache therefore has different requirements from the search table.

Gameplay runs one AI search at a time. The process-wide scorer shares weights, cache and counters. Run independent measured searches in separate processes, as the tournament does. Benchmark runs clear logits between searches, reuse weights and report model loading separately. Each forward timer covers model execution through CPU output. The inclusive inference timer adds cache access, encoding, tensor conversion and legal scoring. Sorting and the rest of search are included in elapsed time.

## Experiments

`benchmark.py` bypasses the game book and records search diagnostics. `benchmarks/sample.py` reuses the dataset split rule. `evaluation/tournament.py` replays paired opening histories before searching. `evaluation/report.py` derives charts from the saved JSON. See [results and reproduction commands](RESULTS.md).
