# What if the growing mesh could fit the scanned human figure?

**Verdict:** supported. On 256 fresh starts, held-out mean surface fit was **0.0376** (95% CI 0.0374–0.0378), below
the preregistered 0.05, and every start scored under 0.05. It took three amendments (surface scoring, penalties
against crumpling, an inherited body map) and three stopped runs. The arms stay partly fused to the torso: 13% of
the gap between them is filled in.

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

Amended before the final run (Amendments 1–3 in Methods):
- the primary is the **surface** fit, H₁ ≤ 0.05;
- the reference for what the setup allows is a direct fit (0.029).

## 2. Methods

| arm | run | grow | target | triangles | split length | steps | warm start | seed |
|---|---|---|---|---|--:|--:|---|---|
| grow-scan | `4a8c` (after `dfe0`, `cd97`, `1f7c`) | 1 | 00249_35 | ≤ 2048 | 1.0 | 1500 | fresh | run id |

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

### Runs

| run | change from the one before | steps | outcome |
|---|---|--:|---|
| `dfe0` | scored on cells (as preregistered) | 175 | stopped on request: switched to surface scoring |
| `cd97` | surface scoring (Amendment 1) | 175 | stopped on request: crumpled, area 65× the figure's |
| `1f7c` | edge and area penalties, 24 splits a tick (Amendment 2) | 375 | stopped on request: a cocoon, plateau near 0.10 |
| **`4a8c`** | inherited body map (Amendment 3) | 1500 | **finished, evaluated** |

- **Evaluated:** only `4a8c`, at `best_path`, the step-1,425 checkpoint (best training held-out score).
- **Evaluation:** `eval_heldout.py` on 256 fresh starts, seed 777.
- **Statistics:** 95% t-interval for the mean fit; Wilson intervals for shares.
- **Limits:** one seed, one scan.

## 3. Results

### Primary: held-out surface fit (256 starts, 56 ticks)

| condition | mean surface fit [95% CI] | median | share < 0.05 | shaped (< 0.1) |
|---|---|--:|--:|--:|
| **held-out** | **0.0376** [0.0374, 0.0378] | 0.0375 | 256/256 | 256/256 |
| rough start (3× noise) | 0.0389 [0.0387, 0.0391] | 0.0387 | 256/256 | 256/256 |
| long run (112 ticks) | 0.0774 [0.0763, 0.0785] | 0.0774 | 0/256 | 254/256 |

### Secondary (mean ± sd over 256 starts)

| condition | worst 5% | volume overlap | cells-only fit | area / figure's | longest edge |
|---|--:|--:|--:|--:|--:|
| held-out | 0.070 ± 0.003 | 0.742 ± 0.016 | 0.050 ± 0.002 | 1.15 ± 0.03 | 3.42 |
| rough start | 0.072 ± 0.004 | — | 0.051 ± 0.002 | 1.15 ± 0.03 | 3.40 |
| long run | 0.160 ± 0.024 | — | 0.095 ± 0.011 | 1.41 ± 0.04 | 4.75 |

### References

| | surface fit | volume overlap | area / figure's |
|---|--:|--:|--:|
| prism at the start | 0.653 | 0.002 | — |
| `4a8c` (held-out) | **0.038** | **0.74** | 1.15 |
| direct fit (no NCA, same setup) | 0.029 | 0.83 | 1.3 |
| the scan against itself (sampling floor) | 0.018 | 1.00 | 1 |

The gap closed between the prism and the direct fit is (0.653 − 0.038) / (0.653 − 0.029) = **98.6%**.

### Training curve (training held-out surface fit, 32 starts)

| step | 100 | 300 | 500 | 700 | 800 | 900 | 1100 | 1300 | 1425 | 1500 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| fit | 0.081 | 0.072 | 0.058 | 0.052 | 0.047 | 0.042 | 0.041 | 0.038 | **0.037** | 0.038 |

- The fit first went below 0.05 at step 800.
- `1f7c` (no body map) was at 0.099 at step 100 and never went below 0.099 in 375 steps.

### Body parts (16 fresh starts, step-1,425 checkpoint)

**Empty space the mesh fills in** (fixed probes, by winding number):

| step | 50 | 225 | 525 | 800 | 1100 | 1425 (final, 16 starts) |
|---|--:|--:|--:|--:|--:|--:|
| gap between the legs | 28% | 22% | 3% | 0% | 1% | **0.2%** |
| gap between arm and torso | 37% | 35% | 28% | 17% | 15% | **12.9%** |

**Body points the mesh misses** (more than 0.1 figure-sizes away): legs 1.8%, arms 0.1%, torso 0.1%, head 0.5%.

The direct fit fills only 4% of the arm gap (3% at 8,192 triangles), so the loss allows separated arms.

## 4. Discussion

**The evidence supports H₁.**
- The interval sits wholly below 0.05: the upper bound is 0.0378, 0.012 under the threshold.
- 256/256 starts pass, and the rough-start condition is only slightly worse (0.039).
- The NCA closed 98.6% of the gap between the prism and a direct fit of the same mesh.

**Mechanism: the inherited body map.**
- Without it (`1f7c`), every cell starts with the same zero hidden state, so nothing tells a leg cell from a
  torso cell. The mesh settled into a cocoon around the figure at a fit of about 0.10.
- With it, each starting cell's position is fixed in three hidden channels, and new cells average their parents'.
  The fit then fell steadily to 0.037.
- The legs separated (0.2% of their gap filled). They grow near two distinct bottom corners of the prism, so left
  and right legs carry different tags.

**Where it falls short.**
- **Arms:** 13% of the arm–torso gap is still filled. It plateaued from step 800. The inner side of the arm and the
  torso facing it carry nearly the same averaged tag, and one shared rule can't easily push one in while the other
  stays.
- **Volume:** overlap is 0.74 against the direct fit's 0.83, consistent with those bridged armpits.
- **Fine detail:** with 2,048 triangles, edges are about 1 unit, the width of an arm. Hands, feet and the face are
  below that.
- **Long run:** at twice the ticks the fit worsens to 0.077, with area 1.41×. The shape is not stable past the
  trained horizon; the rule keeps moving cells after the budget is used.

**Limitations.**
- One seed and one scan.
- The amendments were made after seeing earlier runs (each written into the plan before its run started), so the
  final design was tuned on this scan.
- Checkpoint selection used the training held-out set (32 starts, a different seed).
- The fit and overlap are sampled measures: 4,096 surface samples and 12,000 volume probes.

## 5. Conclusion and next experiment

A closed mesh that grows from a 6-cell prism by splitting stretched edges, each cell sensing only its neighbours,
can shape itself to a scanned human figure: held-out surface fit 0.038, within 30% of a direct fit of the same mesh.
Three things were needed:
- scoring the surface rather than the cells;
- penalties against stretching and folds, with growth spread over the rollout;
- an inherited body map, so cells know which part of the starting prism they descend from.

The remaining failure is the arms, which stay partly fused to the torso.

**Next:** whether **copying one parent's tag instead of averaging** (sharp, lineage-like patches) lets the arms
separate. It is one setting, compared against this run's settings.


## Correction (2026-12-17, after the write-up)

The arm-gap numbers above (13% filled by this run, 4% by the direct fit) used a loose box.
- The box had no front-to-back limit, so most of its probes sat in empty space in front of and behind the body,
  which any mesh leaves empty. That pulled every share down.

**Tighter probes** (20,421 points outside the scan with scan surface on both sides along x, torso inside and arm
outside, at 40–72% of the figure's height; the scan itself bridges 0%):

| mesh | arm gap bridged |
|---|--:|
| direct fit, 2,048 triangles | 13% |
| direct fit, 8,192 triangles | 14% |
| **`4a8c`** (step 1,425, 8 fresh starts) | **37%** (31–44%) |
| `a370`, copied tags (step 800) | 53% |
| `b107`, shrink teacher (step 350) | 41% |

Close-up renders (`data/whatif/shrink-teacher/arms_closeup.png`):
- The NCA meshes have **no distinct arms**: the upper body is a cone with a spiked head.
- **Even the direct fits drape a sheet from the shoulders down past the arms,** at 8,192 triangles as at 2,048.

The surface loss lets a sheet bridge the arm gap cheaply: the sheet lies close to both the arm and the torso.
So the arms are limited by the loss as well as by the growth rule. The claim above that the loss allows separated
arms is withdrawn.
