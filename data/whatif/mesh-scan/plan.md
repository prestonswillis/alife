# Plan — mesh-scan (preregistered 2026-12-17, before any run)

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

## 2. Design

| arm | run | grow | target | triangles | split length | steps | warm start | seed |
|---|---|---|---|---|--:|--:|---|---|
| grow-scan | (run id) | 1 | 00249_35 | ≤ 2048 | 1.0 | 1500 | fresh | run id |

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

## Amendment 1 — surface-to-surface scoring (2026-12-17, before the restarted run)

The user asked to score the generated mesh against the scan's surface rather than its cells, and to restart.
Run `dfe0` (trained and scored on cells) was stopped at step 175 and is not evaluated.

**What changes.**
- **Training loss and primary score (`score=surface`).**
  - 4,096 points are spread over the mesh's triangles by area.
  - Each point's squared distance to the scan's surface (its nearest of 8,192 dense points), and each of the
    2,048 coverage points' squared distance to the mesh's surface (its nearest sample).
  - **Surface fit** = the RMS of both, in units of the figure's size (7.68).
- **Primary:** held-out mean surface fit (256 starts, seed 777), with a 95% t-interval.
  - H₁: ≤ 0.05 (interval's upper bound ≤ 0.05 to support).
  - H₀: above 0.05.
- **Secondary (held-out condition):**
  - **worst 5%:** the 95th percentile of all surface distances;
  - **volume overlap (IoU):** the share of 12,000 fixed probe points in a box 1.3× the figure's that both
    meshes have inside, by winding number;
  - the **cells-only fit** (the old score), for comparison;
  - plus, as before: shaped (< 0.1), rough start, long run, triangles, the training curve.
- **Everything else is unchanged:** grow from the prism, ≤ 2,048 triangles, split length 1.0, 1,500 steps, the
  same settings, `--no-stall-stop`, `best_path` selection.

**References (surface scoring, measured before the run).**

| | surface fit | worst 5% | IoU | cells-only fit |
|---|--:|--:|--:|--:|
| prism at start (4 starts) | 0.653 | 1.36 | 0.002 | 0.654 |
| the scan scored against itself (the sampling floor) | 0.018 | 0.033 | 1.00 | |
| `dfe0`, step-25 checkpoint (cells-trained), 8 starts | 0.098 | 0.184 | 0.43 | 0.106 |

The 0.05 threshold is about 2.7× the sampling floor.

**Pilot (scratch only).**
- 25 steps reached a surface fit of 0.299.
- Peak memory: training 1.4 GB, evaluation 0.6 GB.

## Amendment 2 — against crumpling (2026-12-17, before the restarted run)

The user asked to restart with the two changes below. Run `cd97` (surface scoring, Amendment 1) was stopped on
request at step 175 and is not evaluated.

**Why `cd97` was stopped** (step-100 checkpoint, one rollout):
- all 2,048 triangles by tick 19;
- edges stretched to a median of 5.4 (split length 1.0);
- mesh area 29,284 at tick 56, against the figure's 452: a crumpled sheet.

**What changes.**
- **Penalties in the training loss.**
  - `edge_weight` = 0.05: the mean squared excess of each edge over the split length.
  - `area_weight` = 0.1: the squared log of the mesh's area over the figure's, when it is larger.
- **Growth spread over time.** `split_per_tick` = 24: at most 24 edge splits per mesh per tick, so the
  2,048-triangle budget lasts about 45 ticks instead of 19.
- **Unchanged:** the primary (held-out surface fit ≤ 0.05), the secondaries, and every other setting.
- **New secondary:** the mesh's area over the figure's (1.0 = no folds).

**Pilot** (100 steps, scratch only, one rollout):
- surface fit 0.098, IoU 0.38;
- triangles 664 at tick 19 and 2,048 at tick 56;
- area 8.7× the figure's (against 65× for `cd97`);
- median edge 2.5;
- peak memory 1.4 GB, 1.7 s/step: about 45 min for 1,500 steps.

## Amendment 3 — an inherited body map (2026-12-17, before the restarted run)

The user asked to restart with the change below. Run `1f7c` (Amendment 2) was stopped on request at step 375
and is not evaluated.

**Why `1f7c` was stopped.**
- Its training surface fit plateaued between 0.10 and 0.11 from step 75: one cocoon around the body.
- On its step-100 checkpoint, the share of figure points left uncovered was legs 31%, arms 37%, head 47%.

**Direct fit** (no NCA: the same prism, splitting, budget and loss, with the corner positions optimised
directly):
- surface fit **0.029**, volume overlap 0.83, area 1.3×.
- So the setup can reach the target, and the limit is the growth rule: every cell starts with the same zero
  hidden state, with no body plan.
- This direct fit is now also the **reference for what the setup allows**.

**What changes.**
- `body_map` = 3: each starting prism cell gets its own position (×2) in hidden channels 0–2.
- The rule never changes those channels.
- A cell made by a split averages its parents', so every cell carries where on the prism it came from.
- **Unchanged:** the primary (held-out surface fit ≤ 0.05), the secondaries, and every other setting.

**Pilot** (150 steps, scratch only).
- **Training surface fit:** 0.084 at step 100 (`1f7c`: 0.099 at step 100, never below 0.099).
- **One rollout of the step-100 checkpoint:** surface fit 0.080, volume overlap 0.47, area 1.8×.
- **Uncovered:** legs 19%, arms 18%, head 10%, torso 13%.
- **Peak memory:** 1.4 GB.
