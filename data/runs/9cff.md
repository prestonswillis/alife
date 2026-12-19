# Run 9cff — fine square sheet (96 × 64) fitting the scanned figure

**Verdict:** stopped — on request at step 175 of 1500 (the user ended the scan experiment); not evaluated.

| | |
|---|---|
| run | `9cff` (job `fd7ac3c8`) |
| name | Fine square sheet fits scan 1 |
| experiment | `scan-fit` · square-1 arm |
| compared with | flat start and oracle (references); `5f6f`, the second seed, was stopped at step 0 |
| status | stopped on request at step 175 of 1500 |

## 1. Hypothesis

As preregistered, before Amendment 1 (the reading, target, loss and fit error still hold; the arms and size
changed, below):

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

## 2. Methods

Amendment 1, which replaces the original arms (written before these runs):

(2026-12-17, before any 96 × 64 run)

The user stopped the three 24 × 16 runs (`9523` at step 475, `976e` at 450, `32d8` at 1175), asking for more
polygons, and then for **square sheets only, edges free**. Those runs aren't evaluated. The experiment is now:

| arm | run | lattice | sense | sheet | target points | batch | steps | warm start | seed |
|---|---|---|---|---|--:|--:|--:|---|---|
| square-1 | `9cff` | square | neighbours | 96 × 64 | 6,144 | 4 | 1500 | fresh | 0x9cff |
| square-2 | `5f6f` | square | neighbours | 96 × 64 | 6,144 | 4 | 1500 | fresh | 0x5f6f |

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

## 3. Results

Stopped on request at step 175 of 1,500, so **not evaluated**. Training held-out fit error by step (64 starts,
seed 4242; flat 0.241, oracle 0.0145): 0: 0.241, 25: 0.114, 50: 0.089, 75: 0.087, 100: 0.083, 125: 0.086, 150: 0.081, 175: 0.083.

Best so far: fit error 0.081 at step 150, closing 70% of the gap (training set, not the preregistered test).
