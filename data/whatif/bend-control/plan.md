# Plan — bend-control (preregistered 2026-12-18, before the run)

## 1. Hypothesis

- **Question.** Does the growing mesh shape the capped cylinder better if each cell sets how sharply the surface
  folds at it, instead of moving itself?
- **Background.** This uses the original `mesh-grow` setup.
  - The control `5c30` (cells move themselves) has a held-out mean fit of 0.115 radii, with 0/256 starts under 0.1.
  - Cells setting edge lengths (`4456`) trailed and was stopped.
- **H₁.** Bend control gives a held-out mean fit at least 0.01 lower than `5c30` (≤ 0.105).
- **H₀.** It does not.
- **Independent variable.** `control`: "move" (`5c30`) vs "bend".
  - A cell's last hidden channel, through tanh, sets its fold κ, from −1 to 1.
  - Each tick the mesh relaxes for 10 sweeps. Each sweep, edges move halfway toward a rest length, then each cell
    moves halfway along its surface normal toward height κ × its mean edge length above the mean of its neighbours
    (positive: pointing out).
  - The rest length is fixed: 1.1 × the split length (2.2) while the batch is below 512 triangles, then 0.8 × (1.6).
  - So growth runs on a fixed schedule, and the cells choose only the shape.
  - The movement outputs are unused.
- **Dependent variables.**
  - *Primary:* held-out mean fit (`eval_heldout.py`, 256 starts, seed 777), Welch's t-test against `5c30`'s
    evaluation.
  - *Secondary:* shaped share, rough start, long run, triangles, longest edge, training curve.
- **Prediction.**
  - Supported: ≤ 0.105 with p < 0.05.
  - Refuted: otherwise.

## 2. Design

| arm | run | control | steps | warm start | seed |
|---|---|---|--:|---|---|
| control | `5c30` (trained under `bend-split`) | move | 1500 | fresh | 0x5c30 |
| treatment | (run id) | bend (10 sweeps) | 1500 | fresh | run id |

- **Everything else as in `5c30`:** cylinder, cells-only scoring, ≤ 512 triangles, split at 2.0, hidden 16,
  MLP 128, batch 8, lr 2e-3, ticks 40–64, noise 0.05.
- **Other settings.** `--no-stall-stop`; checkpoint `best_path`.
- **Budget.** About 15–25 min.
- **Confounds.** One seed. The size comes from the fixed schedule, not from learning, so a size mismatch with the
  cylinder cannot be corrected by the cells.
- **Process.** No pilot (per the user).


## Amendment 1 — a fix to the relaxation (2026-12-18, before the rerun)

The first run, `4984`, diverged: NaN from step 25. Two causes, both fixed:
- **Gradients through the normals.** Gradients through the surface normals and edge spans grew without bound over
  480 sweeps. They are now constants in the backward pass; the forward motion is unchanged.
- **Inflation.** A cell's fold move is now matched by its neighbours moving the other way, shared equally, so
  folding reshapes the mesh without inflating it. The fold step is half as large (0.25 of the gap).

Checked on 10 training steps: the extent stayed 5–7, the gradients settled and the loss fell from 13.2 to 9.5.
Everything else is unchanged.
