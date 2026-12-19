# Plan — length-control (preregistered 2026-12-18, before the run)

## 1. Hypothesis

- **Question.** Does the growing mesh shape the capped cylinder better if each cell sets how long its edges should
  be, with the mesh relaxing to those lengths, instead of moving itself?
- **Background.** This uses the original `mesh-grow` setup: cylinder target, cells-only scoring, a prism that
  splits edges longer than 2.0, up to 512 triangles.
  - `1118` (cells move themselves) reached a best training fit of 0.120 and stalled.
  - `5c30`, the control of `bend-split` with the same settings, is training now.
- **H₁.** Length control gives a lower held-out mean fit error than position control by at least 0.01 (radii).
- **H₀.** It does not.
- **Independent variable.** `control`.
  - *Control:* "move". Each tick a cell moves itself by up to 0.6 (its 3 movement outputs).
  - *Treatment:* "length".
    - A cell's last hidden channel ℓ sets the rest length of its edges: an edge (a, b) wants length
      exp((ℓ_a + ℓ_b) / 2), from 0.05 to 20.
    - Each tick, after the hidden update, the mesh relaxes toward those lengths: 10 Jacobi sweeps, each closing half
      of every edge's gap, averaged over a cell's edges. Differentiable.
    - The movement outputs are unused.
    - Growth is unchanged (split edges longer than 2.0), so a cell grows the mesh by asking for long edges.
- **Dependent variables.**
  - *Primary:* held-out mean fit error (`eval_heldout.py`, 256 starts, seed 777), with Welch's t-test.
  - *Secondary:* shaped share (fit < 0.1), rough start, long run, triangles, longest edge, training curve.
- **Prediction.**
  - Supported: treatment mean ≤ control mean − 0.01, with p < 0.05.
  - Refuted: otherwise.

## 2. Design

| arm | run | control | steps | warm start | seed |
|---|---|---|--:|---|---|
| control | `5c30` (trained under `bend-split`, same settings) | move | 1500 | fresh | 0x5c30 |
| treatment | (run id) | length (10 relax sweeps) | 1500 | fresh | run id |

- **Everything else as in `mesh-grow`'s growing arm:**
  - hidden 16, MLP 128, batch 8, lr 2e-3, ticks 40–64, noise 0.05;
  - no penalties, body map, teacher or split limit.
- **Other settings.** `--no-stall-stop`; checkpoint `best_path`.
- **Budget.** About 15–25 min of training, plus about 2 min of evaluation per arm.
- **Confounds.**
  - One seed per arm.
  - In the treatment, the starting prism's edges (about 1.3–1.5) want length 1 at first, so it starts by shrinking.
- **Process.** Per the user: no pilot; only the required (now scoped) staging test.
