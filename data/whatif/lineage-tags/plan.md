# Plan — lineage-tags (preregistered 2026-12-17, before the run)

## 1. Hypothesis

- **Question.** If each new cell copies one parent's body-map tag instead of the average of both, do the arms
  separate from the torso?
- **Background.** In `4a8c` (mesh-scan), new cells averaged their parents' tags.
  - It fit the scanned figure to a held-out surface fit of 0.038.
  - It left 12.9% of the gap between arm and torso filled, against a direct fit's 4%, plateaued from step 800.
  - Explanation: the inner arm and the torso facing it carry nearly the same averaged tag.
  - Copying one parent's tag makes each of the 6 starting cells found a patch with one tag and a sharp border.
    The pilot confirmed this: 1,026 cells, 6 distinct tags.
- **H₁.** The share of the arm–torso gap filled is at most half of `4a8c`'s (≤ 6.5% if `4a8c` measures 12.9% on
  the same starts).
- **H₀.** It is above half of `4a8c`'s.
- **Independent variable.** `copy_tags`: 0 (average, `4a8c`) vs 1 (copy the edge's first endpoint's tag).
- **Dependent variables.**
  - *Primary:* the share of fixed empty probe points between arm and torso that the mesh encloses.
    - The probes are where the figure is empty, at 50–68% of its height and 2.4–3.4 units to either side of the
      centre: 203 points.
    - Measured over 64 fresh starts (seed 777, 56 ticks), the same starts for both checkpoints.
    - Mean with a 95% t-interval.
  - *Secondary:*
    - held-out surface fit (`eval_heldout.py`, 256 starts; must stay ≤ 0.045, not much worse than 0.038);
    - volume overlap, worst 5%, area;
    - the leg-gap share;
    - long run and rough start;
    - the training curve.
- **Prediction.**
  - Supported: treatment arm-gap share ≤ 0.5× control, with intervals not overlapping, and surface fit ≤ 0.045.
  - Refuted: share > 0.5× control.

## 2. Design

| arm | run | copy_tags | steps | warm start | seed |
|---|---|--:|--:|---|---|
| control | `4a8c` (already trained, mesh-scan) | 0 | 1500 | fresh | 0x4a8c |
| treatment | (run id) | 1 | 1500 | fresh | run id |

- **Everything else as in `4a8c`:**
  - surface scoring, edge penalty 0.05, area penalty 0.1;
  - 24 splits a tick, body map 3, ≤ 2,048 triangles, split length 1.0;
  - hidden 16, MLP 128, batch 8, lr 2e-3, ticks 40–64, noise 0.05.
- **Stall rule:** `--no-stall-stop`.
- **Checkpoint:** `best_path`, as for `4a8c`.
- **Budget:** about 1.9 s/step, so about 50 min of training plus about 8 min of evaluation.
- **Known confounds.**
  - One seed per arm, and the control was trained earlier with a different seed.
  - The arm probes are a fixed box, a proxy for "arm separated".
- **Process.** Per the user, no further pilot. The 150-step pilot already run reached a fit of 0.070, against
  `4a8c`'s 0.080 at the same step.
