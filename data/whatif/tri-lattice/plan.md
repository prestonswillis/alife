# Plan — tri-lattice (preregistered 2026-12-17, before any run)

## 1. Hypothesis

**User's hypothesis:** "we used triangle polygons." Read (with the user) as: the sheet's cells sit on a
triangular lattice (each with 6 neighbours, all at the same distance) instead of the square one (8 neighbours:
4 sides at 1, 4 diagonals at √2), in the sheet-fold experiment (`sheet-fold`, where the square lattice's
tested seed `ca89` gathered 256/256 fresh starts into a closed cylinder).

- **Question.** Does a sheet of triangles gather into a closed cylinder as reliably as a sheet of squares,
  and does it tear less on the way?
- **H₁.** The triangular lattice folds held-out starts at least as reliably as the square one, within 5
  points. Secondary, directional: it stretches its links less mid-fold, because a triangle can't shear the
  way a square can.
- **H₀.** The triangular lattice folds held-out starts at least 5 points less often than the square one.
- **Independent variable.** `lattice`: `square` (control) vs `triangular` (treatment).
- **Dependent variables.**
  - *Primary:* held-out **folded rate**, pooled over each lattice's evaluated seeds. 256 fresh starts per seed
    (seed 777), 56 ticks; folded = shape error < 0.1 radii and seam gap < 1.5 spacings (unchanged).
  - *Secondary:*
    - peak stretch: per start, the worst tick's 99th-percentile link length / rest length, averaged;
      square `ca89` = 3.19;
    - stretch at the end (largest link);
    - folded rate from rough starts (3× noise) and after twice the ticks (long run);
    - first step with training held-out shape score ≥ 0.9;
    - how many seeds the stall rule stops.
- **Prediction.**
  - Supports H₁: the triangular pooled folded rate is ≥ square's − 5 points (one-sided non-inferiority
    z-test, p < 0.05).
  - Refutes H₁: the triangular rate is lower by ≥ 5 points, or no triangular seed finishes training.
  - The stretch prediction is supported if the triangular mean peak stretch is ≥ 20% lower than square's.

## 2. Design

Code change, default unchanged. New setting `lattice` (default `square`) in `lab/experiments/sheet_fold`.
Checked before any run: the square default replays `ca89`'s 57 frames and its evaluation bit for bit.

| arm | lattice | steps | warm start | seed |
|---|---|--:|---|---|
| triangular-1 | triangular | 1500 | fresh | run id |
| triangular-2 | triangular | 1500 | fresh | run id |
| square-1 | square | 1500 | fresh | run id |
| square-2 | square | 1500 | fresh | run id |

New square seeds, trained now with the same code version as the triangular ones, form the control. The
earlier `sheet-fold` square seeds (`ca89`, `7fbc`, `d96e`, `513a`) are a reference only, not part of the test.

Everything else is fixed, as in `sheet-fold`:
- the sheet: 24 × 16 cells, hidden 16, MLP 128;
- training: batch 8, Adam lr 2e-3, the same schedule, ticks 40–64, noise σ 0.05, fire rate 0.5,
  moves ≤ 0.6 per tick, the pairwise-distance loss.

The two lattices differ in more than the neighbours:
- **Shape.** The triangular sheet is a parallelogram with rows √3/2 apart, so it is 13.9 units long against 15,
  and its seam closes along a slant. It has the same 384 cells and the same cylinder radius.
- **Inputs.** Its cells sense 6 neighbours (136 inputs) against 8 (176).

- **Checkpoint selection.** `best_path` for every arm (best training held-out shape score).
- **Evaluation.** `eval_heldout.py`, 256 starts, seed 777, three conditions, now also measuring stretch.
- **Statistics.**
  - Folded rate: Wilson 95% intervals, and a one-sided non-inferiority z-test (margin 5 points, α 0.05).
  - Stretch: Welch t-test on the per-start peak stretch.
  - Uncorrected.
- **Stall rule.** The experiment's own (solved mark 0.9, as amended in `sheet-fold`). A stopped arm isn't
  evaluated; if a lattice has no finished seed, the primary is reported as untestable for it.
- **Budget.** 4 arms in parallel, about 15–25 min, plus about 1 min of evals.
- **Known confounds.** Two seeds per lattice; in `sheet-fold`, 1 of 4 square seeds didn't learn before the
  stall rule stopped it. Shape and input-size differences, as above.
- **Pilot (before this plan, scratch only).** One triangular run of 400 steps: shape score 0.885 at step 400,
  0.2 s/step (square 0.3).
