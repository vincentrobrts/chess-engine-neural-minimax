# Search efficiency and match results

**Classical ordering was the most reliable improvement.** Full policy spent 3.06 seconds scoring moves and also expanded more nodes than classical search. Root-only reduced aggregate time but was slower on the median position. These measurements leave a playing-strength advantage unresolved.

## Baseline audit

The starting point was commit `51d7c372dfc6c02d865659a3da86a542b6650fe4` on `main`, with local changes in README.md, constants.py, docs/AI_MODES.md, main.py and ui.py covering default mode, experimental labels, dropdown and move scrolling. Search, weights and training code matched the commit. All 15 original unittest cases passed in 2.776 seconds with the pinned dependencies. The book loader accepted 3,641 lines.

The original worker created a second game and lost opening selection. Missing worker results silently selected a legal move. The clock could expire during application and still allow the move. Root searches could play through automatic draws. The original inference cache also merged some distinct en-passant inputs. The regression suite covers these cases.

The original five-position run used the pre-v2 code, one warm-up, two measured runs and the default CPU thread setting. It reproduced a 54.7% median per-position reduction in nodes for full policy against natural ordering, accompanied by a 31.8% median time increase. Both returned the same scores. A separate v2 ordering check disabled quiescence and the table and measured one classical run per position. It reproduced the original scores and the natural-order node counts.

| Development position | Original natural nodes | Original full nodes | Original natural ms | Original full ms | v2 classical nodes, static horizon |
|---|---:|---:|---:|---:|---:|
| Start | 883 | 823 | 37.1 | 143.2 | 613 |
| Italian | 4,320 | 2,462 | 229.3 | 302.3 | 2,077 |
| Tactical | 7,028 | 1,753 | 359.8 | 247.9 | 1,592 |
| Quiet | 17,632 | 2,088 | 906.8 | 297.5 | 1,922 |
| Endgame | 371 | 168 | 16.9 | 39.7 | 204 |

## Experimental design

Windows 11 build 26300, Intel family 6 model 141 stepping 1, 16 logical CPUs, Python 3.12.14, chess 1.11.2, NumPy 2.2.4 and PyTorch 2.6.0+cpu. Measurements used a local working tree based on the audited commit. JSON files record configuration, platform, checkpoint digest and per-run diagnostics. Scheduling and CPU load can affect timings. Benchmark and match processes shared the machine with ordinary development activity.

The [suite](../benchmarks/positions.jsonl) has four positions per category, interleaved by category. Seed 42 shuffles local opening lines. In-check endpoints or positions with four or more legal captures enter the tactical pool first. Remaining endpoints at plies 5–10 and 18+ supply openings and middlegames. Endgames use seeded random placements of kings and pawns with optional minor pieces or rooks. The generator requires valid, nonterminal positions with multiple moves. Tactical membership describes move availability, with no forced-win label.

Every suite position and tournament starting position maps to the original SHA-256 test partition. This excludes exact normalized training and validation keys under the documented pipeline. The raw dataset is absent, so membership in the original 24,811 test examples is unknown. Related positions, continuations and transpositions can overlap. The original five positions served as development fixtures. Tournament openings exclude the 16 suite keys.

## Matched depth

Depth 3, four CPU threads, one warm-up per strategy and position, two measured runs, 224 raw searches. The runner rotates strategy order, clears logits before each search and shares loaded weights. All use three tactical plies, a 32,768-slot table and the same evaluator. Nodes include iterative deepening, quiescence and partial work. Scores agreed on all 16 positions. Repeated node and cutoff counts were deterministic. Totals sum per-position medians, which give long searches more weight than short ones. [Raw fixed-depth measurements](../benchmarks/results/depth3.json)

| Strategy | Nodes | Time (ms) | Policy scoring (ms) | Forwards | Faster than classical |
|---|---:|---:|---:|---:|---:|
| Natural | 516,000 | 36,727 | 0 | 0 | 0/16 |
| Classical | 68,227 | 4,904 | 0 | 0 | — |
| Full | 78,721 | 8,585 | 3,063 | 2,280 | 1/16 |
| Root | 66,554 | 4,555 | 26 | 16 | 7/16 |
| First two plies | 73,928 | 5,884 | 639 | 469 | 1/16 |
| Adaptive | 65,939 | 4,657 | 27 | 12 | 5/16 |
| Hybrid ranks | 67,535 | 7,706 | 2,763 | 2,148 | 0/16 |

![Search nodes, runtime and inclusive inference time by ordering strategy](../assets/search.png)

Classical ordering reduced total nodes by 86.8% and elapsed time by 86.6% relative to natural ordering. Full ordering took 75.1% longer than classical. Hybrid ranks saved 692 nodes but took 57.1% longer. Root-only saved 7.1% in aggregate, with a median per-position time change of **+2.2%**. Adaptive saved 5.0% in aggregate, with a median change of +3.0%. At this depth adaptive policy can only trigger at the final iteration's root. Two repeats and a small suite provide limited evidence for choosing between selective strategies.

### Isolating the tactical horizon and table

In a separate classical-only run, we varied the two settings independently on the same 16 positions, with two measurements after warm-up. Each row sums per-position medians. [Raw ablation measurements](../benchmarks/results/ablation.json)

| Tactical plies | Table slots | Nodes | Time (ms) | Score hits |
|---:|---:|---:|---:|---:|
| 0 | 0 | 24,646 | 1,901 | 0 |
| 0 | 32,768 | 24,521 | 1,871 | 2 |
| 3 | 0 | 68,597 | 4,851 | 0 |
| 3 | 32,768 | 68,227 | 4,123 | 1 |

Quiescence increased work and changed 15 of 16 scores. It resolves the poisoned capture in the regression suite, but this run provides no independent strength estimate for the extension. Enabling the table preserved every matched-horizon score. Equal-depth score reuse was rare at depth 3. Shallower entries can also improve ordering. The same enabled configuration measured 4,904 ms in the main comparison and 4,123 ms here. That variation and the fixed block order make a table-specific speedup or a small neural advantage difficult to establish.

## Inference cost

A separate starting-board microbenchmark loaded weights in 21.3 ms, then ran five warm-ups and 50 cold-logit measurements per setting. Median forward / inclusive scoring times in milliseconds were 1.149 / 1.299 at one thread, 0.896 / 1.030 at two, 0.752 / 0.911 at four and 0.724 / 0.891 at eight. An initial probe favored four threads, which was fixed for all comparisons. The small differences between four and eight varied across probes. [Raw latency samples](../benchmarks/results/profile.json)

Across the depth-3 suite full ordering averaged 1.09 ms per forward (2,491 ms divided by 2,280). Its cache had 485 hits and 2,280 misses, a 17.5% hit rate, and peaked at 2,062,464 bytes of logits. Root-only had 32 hits and 16 misses, a 66.7% hit rate, and 7,872 bytes of payload. A miss corresponds to one forward. These counts use per-position medians. Cache bytes exclude Python and tensor bookkeeping. The LRU ceiling is 16,121,856 payload bytes. No model conversion or retraining was used.

## Matched time

One measured search per strategy on the first four positions, one per category, with loaded weights, cold logits and no warm-up search. Time is a soft wall-clock budget. The reserve is 5% up to 50 ms, so nominal 250, 1,000 and 5,000 ms budgets target 237.5, 950 and 4,950 ms. The depth ceiling was 64. Each cell shows **mean completed depth / summed reference loss** for four positions. [250 ms](../benchmarks/results/time250.json) · [1 second](../benchmarks/results/time1000.json) · [5 seconds](../benchmarks/results/time5000.json)

| Budget | Natural | Classical | Full | Root |
|---|---:|---:|---:|---:|
| 250 ms | 1.75 / 205 | 2.50 / 185 | 2.00 / 280 | 2.25 / 280 |
| 1 second | 2.50 / 275 | 3.75 / 15 | 2.75 / 180 | 3.50 / 15 |
| 5 seconds | 3.25 / 0 | 4.75 / 0 | 3.75 / 15 | 4.75 / 190 |

![Mean completed depth by time budget](../assets/depth.png)

After timing, the runner scores the chosen move with a full-window classical depth-3 search and subtracts it from the best score at that depth from the mover's perspective. Zero allows tied moves. A pawn is 100 units. This measures agreement with a shallow reference that can penalize a better, deeper move. The root-only 5-second loss includes 175 units from a single tactical position. Independent move quality and general strength remain uncertain.

## Paired games

The main pilot used 50 distinct eight-ply prefixes from seed-shuffled opening lines, repeated with colors reversed for each challenger. The runner replayed each opening with full history and disabled further book play. Each move received 30 ms, with one PyTorch thread per process and five parallel workers. Games ended by checkmate (101), automatic fivefold repetition (94) or a declared draw at 320 additional plies (5). Replay verified all 200 move sequences and terminations. [Raw games and per-side counters](../benchmarks/results/matches.json)

| Challenger vs classical | Wins | Draws | Losses | Score | 95% paired bootstrap interval |
|---|---:|---:|---:|---:|---:|
| Full | 24 | 54 | 22 | 51.0% | 44.0–58.0% |
| Root | 27 | 45 | 28 | 49.5% | 43.5–55.5% |

![Wins, draws and losses against classical ordering at 30 ms](../assets/matches.png)

A win earns one point and a draw half. Each interval resamples the 50 opening pairs with replacement 5,000 times and takes percentile endpoints using seed 42. Both include 50%. Related openings, timing jitter and short clocks restrict interpretation. A deadline overrun counts as a timing diagnostic. Games use no time forfeits. Classical, full and root-only respectively averaged 28.64, 29.04 and 28.61 ms. They exceeded 30 ms on 0.25%, 13.75% and 0.23% of moves. Depth-zero fallbacks occurred on 463/8,748, 475/4,414 and 272/4,330 moves. This limits conclusions about deeper play.

### Longer-clock check

A separate 250 ms run used seed 84 and five opening pairs per challenger, with the same worker and thread settings. Across 3,017 searched moves, every search completed at least one iteration. Classical averaged 3.20 plies, full policy 2.18 and root-only 3.18. Full recorded 1 win, 1 draw and 8 losses. Root-only recorded 7 wins, 1 draw and 2 losses. Replay confirmed 18 checkmates, one automatic 75-move draw and one capped draw. These ten games per challenger provide a timing check. With only five pairs and different opening samples, the score swings cannot establish a strength trend or isolate the effect of clock length. [Raw 250 ms games](../benchmarks/results/matches250.json)

## Reproduction

Run from the project root after installing the runtime requirements. Regenerating the suite is optional. The historical comparison uses `python benchmark.py --depth 3 --runs 2 --mode minimax --mode minimax_policy_ordered` at the audited commit.

```bash
python -m benchmarks.sample
python -m benchmarks.ablation --json benchmarks/results/ablation.json
python -m benchmarks.profile_policy --json benchmarks/results/profile.json
python benchmark.py --strategy natural --strategy classical --depth 3 --runs 1 --qdepth 0 --tt-size 0 --no-warmup
python benchmark.py --positions-file benchmarks/positions.jsonl --threads 4 --strategy natural --strategy classical --strategy full --strategy root --strategy first --strategy adaptive --strategy hybrid --depth 3 --runs 2 --json benchmarks/results/depth3.json
python benchmark.py --positions-file benchmarks/positions.jsonl --threads 4 --strategy natural --strategy classical --strategy full --strategy root --max-positions 4 --time-ms 250 --reference-depth 3 --runs 1 --no-warmup --json benchmarks/results/time250.json
python benchmark.py --positions-file benchmarks/positions.jsonl --threads 4 --strategy natural --strategy classical --strategy full --strategy root --max-positions 4 --time-ms 1000 --reference-depth 3 --runs 1 --no-warmup --json benchmarks/results/time1000.json
python benchmark.py --positions-file benchmarks/positions.jsonl --threads 4 --strategy natural --strategy classical --strategy full --strategy root --max-positions 4 --time-ms 5000 --reference-depth 3 --runs 1 --no-warmup --json benchmarks/results/time5000.json
python -m evaluation.tournament --pairs 50 --time-ms 30 --workers 5 --threads 1 --json benchmarks/results/matches.json
python -m evaluation.tournament --pairs 5 --time-ms 250 --workers 5 --threads 1 --seed 84 --json benchmarks/results/matches250.json
python -m pip install matplotlib==3.10.3
python -m evaluation.report
```

The charts read the example filenames above. Fixed-depth ordering can be repeated exactly on the same software stack. Timed depth, chosen moves, game outcomes and latency can vary. Longer paired runs on dedicated hardware and an independent engine reference would help test whether selective inference improves play.
