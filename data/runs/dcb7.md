# Run dcb7 — square lattice, edges held at length (control)

**Verdict:** pending — training 1,500 steps; whether a square sheet whose edges can't stretch still gathers into a closed cylinder, the control the held triangular sheets are compared with.

| | |
|---|---|
| run | `dcb7` (job `e4064d60`) |
| name | Held square sheet 2 |
| experiment | `held-edges` · square-held-2 arm (control) |
| compared with | `5215` (square-held-1), `4d09` (triangular-held-1), `9c4e` (triangular-held-2) |
| status | training, 1,500 steps |

## 1. Hypothesis

**User's hypothesis:** "we held the lengths constant for squares vs triangles?" Read as follows.
- Every tick, after the cells move, each of the sheet's mesh edges is pulled back to its rest length (1), as a
  cloth simulation does. The sheet can then bend but not stretch.
- Square vs triangular lattices are compared under that rule.
- This follows `tri-lattice`. There, with free cells, triangles folded about as often as squares (98.0% vs
  99.8%), but tore 20% more mid-fold and lost the shape when run on. The report proposed this test because a
  triangle mesh's rigidity can only matter when something holds the links.

What "held" means differs by lattice; that difference is the point of the comparison:
- **Square:** its 4 side edges are held. The diagonals are still sensed but not held, so a square can shear
  into a rhombus.
- **Triangular:** all 6 edges are held, so each triangle keeps its shape and the sheet can only bend along its
  edges.

The target cylinder (circumference 24) nearly satisfies both: its edges across the width are 0.997 long.

- **Question.** When a sheet's edges can't stretch, does a sheet of triangles still gather into a closed
  cylinder as reliably as a sheet of squares?
- **H₁.** The triangular lattice folds held-out starts at least as reliably as the square one, within 5 points.
- **H₀.** It folds at least 5 points less often.
- **Independent variable.** `lattice`: `square` (control) vs `triangular` (treatment), both with `hold=edges`.
- **Dependent variables.**
  - *Primary:* held-out **folded rate**, pooled over each lattice's evaluated seeds. 256 fresh starts per seed
    (seed 777), 56 ticks; folded = shape error < 0.1 radii and seam gap < 1.5 spacings (unchanged).
  - *Secondary:*
    - folded rate from rough starts (3× noise) and after twice the ticks (long run);
    - shape error;
    - first step with training held-out shape score ≥ 0.9;
    - how many seeds the stall rule stops;
    - the residual stretch of the held edges, as a check that the hold works (peak 99th-percentile link
      ratio over all links; for squares this includes the free diagonals).
  - *Reference only, not a test:* each held lattice against its free-cell `tri-lattice` seeds, on the same
    numbers.
- **Prediction.**
  - Supports H₁: the triangular pooled folded rate is ≥ square's − 5 points (one-sided non-inferiority
    z-test, p < 0.05).
  - Refutes H₁: lower by ≥ 5 points, or no triangular seed finishes training.

## 2. Methods

**Code change, default unchanged.** New setting `hold` (`none` default, or `edges`) in `lab/experiments/sheet_fold`:
- After each tick's moves, 20 coloured Gauss–Seidel sweeps (over-relaxed 1.5) pull every held edge toward
  length 1. The step is differentiable, so training sees it as part of the world.
- Checked before any run: the default replays `ca89` (square) and `6077` (triangular) frame for frame and
  evaluation for evaluation.
- Measured on pilots: held edges stay within 0.04% (square) and 1.2% (triangular) on average, with worst-tick
  99th percentiles of 1.005 and 1.058.

| arm | run | lattice | hold | steps | warm start | seed |
|---|---|---|---|--:|---|---|
| square-held-1 | `5215` | square | edges | 1500 | fresh | 0x5215 |
| square-held-2 | `dcb7` | square | edges | 1500 | fresh | 0xdcb7 |
| triangular-held-1 | `4d09` | triangular | edges | 1500 | fresh | 0x4d09 |
| triangular-held-2 | `9c4e` | triangular | edges | 1500 | fresh | 0x9c4e |

Everything else is fixed, as in `sheet-fold` and `tri-lattice`:
- the sheet: 24 × 16 cells, hidden 16, MLP 128;
- training: batch 8, Adam lr 2e-3, the same schedule, ticks 40–64, noise σ 0.05, fire rate 0.5, moves ≤ 0.6
  per tick, the pairwise-distance loss.

- **Checkpoint selection.** `best_path` for every arm (best training held-out shape score).
- **Evaluation.** `eval_heldout.py`: 256 starts, seed 777, three conditions, with stretch.
- **Statistics.**
  - Folded rate: Wilson 95% intervals, and a one-sided non-inferiority z-test (margin 5 points, α 0.05).
  - Two-sided two-proportion z-tests on the secondaries. Uncorrected.
- **Stall rule.** The experiment's own (solved mark 0.9). A stopped arm isn't evaluated; if a lattice has no
  finished seed, the primary is untestable for it.
- **Budget.** About 2.8 s/step whether run alone or 4 in parallel, so about 70 min of training plus about 5–10
  min of evals. The user chose this over 1,000 steps.
- **Known confounds.**
  - Two seeds per lattice.
  - The two lattices hold different numbers of edges (square 728, triangular 1,073), and the projection holds
    the triangular one less tightly (residual above).
  - Shape and input differences as in `tri-lattice`: the triangular sheet is a parallelogram 13.9 long against
    15, with a slanted seam, and 136 inputs against 176.
- **Pilots (before this plan, scratch only, under an earlier, weaker hold).** 400 steps each. Best shape score
  0.79 (square) and 0.46 (triangular). They learned to push against the weaker hold (links to about 1.3×),
  which is why the hold was strengthened.

## 3. Results

Pending: training.
