# Plan — scan-fit (preregistered 2026-12-17, before any run)

## 1. Hypothesis

**User's hypothesis:** "we trained the triangle mesh (non-static edges) to approximate the 00249_35 scan." Read as:
- the sheet NCA on the triangular lattice, its cells free to move (edges not held, as in `tri-lattice`), is
  trained to shape itself to the scanned figure `00249_35` instead of a cylinder;
- the scan is a textured photogrammetry mesh of a standing person, 24,948 vertices; geometry only is used.

**Target.**
- 1,536 points spread evenly over the scan's surface (area-weighted, fixed seed).
- Centred, and scaled so the figure's surface area equals the flat sheet's (332.6 square spacings). The figure is
  then 23.6 × 10.7 × 4.5 spacings.
- Turned so its height runs along the sheet's 24-cell width.

**Loss.** Chamfer distance: each cell to its nearest scan point, plus each scan point to its nearest cell, with the
sheet centred (where it ends up doesn't matter; how it is turned does). The cells sense neighbour offsets in the
world frame, so they can tell which way is which.

**Fit error.** The RMS of both nearest distances, in units of the figure's size (its radius of gyration, 6.54
spacings). Reference points, measured before this plan:
- **flat start:** 0.244 (mean of 64 starts);
- **best possible for these 384 cells** ("oracle"): **0.047**, from optimising the cells' positions directly,
  with no rule. That fit tears the sheet: its links stretch to 3.5× (99th percentile).

The **gap closed** is (0.244 − fit) / (0.244 − 0.047): 0 is the flat sheet, 1 the oracle.

- **Question.** Can a sheet of triangles, each cell sensing only its neighbours, learn to shape itself to a
  scanned human figure?
- **H₁.** The triangular NCA closes at least 75% of the gap on held-out starts (mean), and more than the control
  whose cells sense only themselves.
- **H₀.** It closes less than 75%, or no more than the control.
- **Independent variable.** `sense`: `neighbours` (treatment) vs `self` (control).
- **Dependent variables.**
  - *Primary:* held-out mean gap closed (256 fresh starts, seed 777, 56 ticks), pooled over the treatment seeds.
  - *Secondary:*
    - **fitted rate:** fit error < 0.07, i.e. within 1.5× of the oracle;
    - coverage: the share of scan points within 1 spacing of a cell;
    - the rough-start and long-run conditions;
    - stretch (peak 99th-percentile link), compared with the oracle's 3.5;
    - training curves.
- **Prediction.**
  - Supports H₁: pooled mean gap closed ≥ 0.75, its 95% CI lower bound above the control's mean, and a Welch
    t-test on per-start fit error p < 0.05.
  - Refutes H₁: below 0.75, or not distinguishable from the control.

## 2. Design

**Code change, default unchanged.** New setting `target` (`cylinder` default, or a path to an .obj) in
`lab/experiments/sheet_fold`:
- training uses the Chamfer loss and the fit error; evaluation adds coverage;
- the sim draws the scan's points as pale dots in the sheet's depth order.
- Checked before any run: the default replays `ca89` and `6077` frame for frame and evaluation for evaluation.

| arm | lattice | sense | target | steps | warm start | seed |
|---|---|---|---|--:|---|---|
| triangular-1 | triangular | neighbours | 00249_35 | 1500 | fresh | run id |
| triangular-2 | triangular | neighbours | 00249_35 | 1500 | fresh | run id |
| self-control | triangular | self | 00249_35 | 1500 | fresh | run id |

Everything else is fixed, as in `tri-lattice`:
- the sheet: 24 × 16 cells, hidden 16, MLP 128;
- training: batch 8, Adam lr 2e-3, the same schedule, ticks 40–64, noise σ 0.05, fire rate 0.5, moves ≤ 0.6 per
  tick, edges free (`hold=none`).

- **Checkpoint selection.** `best_path` for every arm (best training held-out score, 1 − fit error).
- **Evaluation.** `eval_heldout.py`: 256 starts, seed 777, three conditions (held-out, rough start, long run).
- **Statistics.** Mean gap closed with a 95% t-interval. Welch t-tests on per-start fit error. Wilson intervals
  and two-proportion z-tests on the fitted rate. Uncorrected.
- **Stall rule.**
  - Treatment arms: the experiment's own (solved mark 0.9, so an arm at fit error < 0.1 is never stopped).
  - **Control: `--no-stall-stop`.** A self-sensing control isn't expected to learn; this lets it be evaluated
    rather than stopped at step 300 (about 4 min).
- **Budget.** About 0.3 s/step, so 3 arms in parallel take about 10–15 min, plus about 2 min of evals.
- **Known confounds.**
  - One scan, one scale and one orientation.
  - Two treatment seeds.
  - The figure is fairly flat at this scale, so a flat sheet is already close (0.244). The gap closed, not the
    raw error, is the primary for that reason.
  - Chamfer allows tearing and folding over; the sheet's order isn't scored.
- **Pilots (before this plan, scratch only).** 300 steps each.
  - Neighbours: fit error 0.082 at step 250 (gap closed about 0.82).
  - Self: 0.240, i.e. no learning.

## Amendment 1 (2026-12-17, before any 96 × 64 run)

The user stopped the three 24 × 16 runs (`9523` at step 475, `976e` at 450, `32d8` at 1175), asking for more
polygons, and then for **square sheets only, edges free**. Those runs aren't evaluated. The experiment is now:

| arm | lattice | sense | sheet | target points | batch | steps | warm start | seed |
|---|---|---|---|--:|--:|--:|---|---|
| square-1 | square | neighbours | 96 × 64 (6,144 cells, 5,985 quads) | 6,144 | 4 | 1500 | fresh | run id |
| square-2 | square | neighbours | 96 × 64 | 6,144 | 4 | 1500 | fresh | run id |

- **Changed from the plan.**
  - The sheet is 96 × 64 on the square lattice, with no triangular arms.
  - There is no self-sensing control: the 24 × 16 one stayed at the flat start, 0.240 against flat 0.244, by
    step 1175.
  - Batch 4, because batch 8 needs about 6 GB and takes 6.3 s/step; batch 4 takes 1.85 s/step.
  - 6,144 target points (one per cell).
- **References at this size, measured before launch.**
  - Flat start: 0.241 (16 starts).
  - **Oracle: 0.0145**, from cells placed directly (1,200 iterations, converged by 200); it tears the sheet,
    with links to 12.6× (99th percentile).
  - The figure is 101.6 × 45.2 × 18.9 spacings.
- **Primary (unchanged in form).** Held-out mean gap closed = (0.241 − fit) / (0.241 − 0.0145), pooled over
  both seeds. **H₁: ≥ 0.75.** No control comparison.
- **"Fitted" at this size.** Fit error < 0.022 (1.5× the oracle), counted from the per-start fit errors; the
  code's fixed 0.07 mark is reported too.
- **Known limit.** Each tick a cell hears only its neighbours, and half the cells update. In 40–64 ticks a cell
  in the middle hears from about 28 cells away, so it may not learn where on the 96 × 64 sheet it is (head or
  feet). Ticks are kept as before; a shortfall here is a reason to try more ticks next.
- **Budget.** 2 arms in parallel, about 1–1.5 h, plus about 5 min of evals.

## Amendment 2 (2026-12-17, at step 0, before any result)

The user asked for one seed only. `5f6f` (square-2) was stopped at step 0 and isn't evaluated; the experiment is
`9cff` (square-1) alone. With one seed the result can show what this rule can do on this scan, not how reliably
training gets there.

## Stopped (2026-12-17)

The user ended the experiment with `9cff` at step 175; nothing was evaluated.
