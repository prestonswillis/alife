# Run bad5 — plus-shaped organism holds 15 cells

**Verdict:** On a 72×72 world with stronger harvest, evolution found an organism that grows into a small plus of about 15 cells and then stops: it holds that size from tick 65 to the end.

| | |
|---|---|
| run | `bad5` (no job file: before the job system) |
| name | Plus-shaped organism · 15 cells |
| family | Organism — terrain sight and memory |
| last updated | 2025-12-10 |
| status | done at generation 19 / 19 |
| best training fitness | 1,255 cell-ticks |
| code | commit `b5a98af` (“updates”), `Optimized/current/main.py` |
| best checkpoint | `data/history/cnn_bad5_gen19_1255.000000.pt` |

## 1. Question

With a larger world, ten times the harvest rate and much smaller mutations, does the organism still keep growing?

## 2. Methods

Each cell runs the same small CNN on its 3×3 neighbourhood; its outputs say how much energy goes to each neighbour and where a new cell may grow. A small CPPN (a network of position) writes the CNN's weights, and a genetic algorithm evolves the CPPN. Fitness is the number of cells alive summed over the rollout (cell-ticks).

| setting | value |
|---|---|
| world | 72×72 torus, one seed cell |
| rollout | 100 ticks |
| energy harvest / decay | 0.1 / 0.01 per tick |
| CNN inputs | 18 per cell |
| population | 16, mutation rate 0.01, magnitude 0.05 |

## 3. Results

| generation | best fitness |
|--:|--:|
| 16 | 1,233 |
| 17–19 | 1,255 |

Only generations 16–19 were saved. The organism has 4 cells at tick 10, 9 at tick 25 and peaks at 17 around tick 44; from tick 65 it holds exactly 15 cells in one piece, a plus about 4×5 cells across.

Replayed in the viewer with the frozen code of commit `b5a98af` (`web_viewer/sims/vendor/org_updates`); the replay gives 1,255, the score saved in the checkpoint's name.

## 4. Discussion

Fitness rewards cells alive, so a larger organism would score more; this one stops anyway. It is the first organism in the project that settles at a fixed size, which later runs (`5bf6`, `c529`) also do.
