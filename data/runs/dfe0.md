# Run dfe0 — growing mesh fitting the scanned figure

**Verdict:** stopped — on request at step 175 of 1500, to restart the experiment with surface-to-surface scoring; not evaluated. Restarted as `cd97`, trained and scored surface to surface (plan Amendment 1).

| | |
|---|---|
| run | `dfe0` (job `cfbb4f28`) |
| name | Growing mesh fits figure |
| experiment | `mesh-scan` · grow-scan arm (single arm) |
| compared with | references only: the prism start and evenly spread cells; the cylinder run `1118` used the same rule |
| status | stopped on request at step 175 of 1500 |

## 1. Hypothesis

**User's hypothesis:** "the new growing solution can fit the human model." Read as follows.
- The growing closed mesh of `mesh-grow` is used unchanged: it starts as a prism, auto-splits stretched edges,
  and its free cells sense only their mesh neighbours.
- It is trained to the scanned figure `00249_35` instead of the cylinder.
- This is a single-arm capability test, with reference points instead of a control.

**Target.**
- The scan's surface, as 8,192 dense points (for each cell's distance to it) and 2,048 coverage points.
- Scaled so its area equals the cylinder's (452 square units), and centred, with its up direction along the
  prism's axis.
- The figure is then 12.1 × 5.0 × 27.5 units, with a size (radius of gyration) of 7.68.

**Budget.**
- Up to **2,048 triangles** (1,026 cells) instead of 512, because limbs are thin.
- Split length **1.0** instead of 2.0, giving the same cell density per area as before.

**Fit error.** The RMS of each cell's distance to the figure and each figure point's distance to its nearest
cell, in units of the figure's size. References, measured before this plan:
- the prism at the start: **0.652**;
- 1,026 cells spread as evenly as possible over the figure (farthest-point sampling; no mesh, no rule):
  **0.0257**.

The **gap closed** is (0.652 − fit) / (0.652 − 0.0257).

- **Question.** Can a closed mesh that grows from a small prism, each cell sensing only its neighbours, shape
  itself to a scanned human figure?
- **H₁.** Held-out mean fit error ≤ **0.05**, within 2× the even-spread reference: arms, legs and head resolved,
  not just a skin around the figure.
- **H₀.** Mean fit error above 0.05.
- **Independent variable.** None; single arm.
- **Dependent variables.**
  - *Primary:* held-out mean fit error (256 fresh starts, seed 777, 56 ticks), with a 95% t-interval.
  - *Secondary:*
    - the share of starts with fit < 0.05;
    - the gap closed;
    - shaped (fit < 0.1);
    - the rough-start and long-run conditions;
    - triangles at the end;
    - the training curve.
- **Prediction.**
  - Supports H₁: the mean fit ≤ 0.05, with the interval's upper bound ≤ 0.05.
  - Refutes H₁: the mean is above 0.05.
  - Partial: the interval straddles 0.05.

## 2. Methods

| arm | run | grow | target | triangles | split length | steps | warm start | seed |
|---|---|---|---|---|--:|--:|---|---|
| grow-scan | `dfe0` | 1 | 00249_35 | ≤ 2048 | 1.0 | 1500 | fresh | 0xdfe0 |

- **Everything else as in `mesh-grow`:**
  - hidden 16, MLP 128;
  - batch 8, Adam lr 2e-3 with the same drops;
  - ticks 40–64, noise σ 0.05, fire rate 0.5, moves ≤ 0.6.
- **Checkpoint selection.** `best_path` (best training held-out score, 32 starts, seed 4242).
- **Evaluation.** `eval_heldout.py`: 256 starts, seed 777, three conditions.
- **Stall rule: `--no-stall-stop`.** In `mesh-grow` the rule stopped both arms while they were still slowly
  improving, and with a single arm there's nothing to compare a stopped run with. The run gets its full 1,500
  steps.
- **Budget.** About 1.4 s/step, so about 35 min of training plus about 2 min of evals.
- **Known limits.**
  - One seed and one scan.
  - The fit measures distance to cells, not to the triangles' surfaces, so spikes cost little.
  - The distance to the figure is unsigned, so a cell inside the body isn't penalised.
  - Cells hear only their neighbours: on a mesh of about 1,000 cells, a cell may not learn where on the body
    it belongs within 40–64 ticks.
- **Pilot (before this plan, scratch only).** 150 steps.
  - Fit error 0.107 (gap closed 0.87).
  - All 2,048 triangles by step 50.
  - It wrapped the figure as one spiky skin, with no limbs resolved.

## 3. Results

Stopped on request at step 175, not evaluated. Training held-out fit error (vertex-based, 32 starts) by step: 0: 0.652, 25: 0.103, 50: 0.111, 75: 0.110, 100: 0.099, 125: 0.101, 150: 0.097, 175: 0.135. The mesh filled its 2,048 triangles by step 25.
