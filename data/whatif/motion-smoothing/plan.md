# Plan — motion-smoothing (preregistered 2026-12-18, before the run)

## 1. Hypothesis

- **Question.** Does smoothing how cells move make the growing mesh fit the capped cylinder better and hold its
  shape over long runs? The smoothing: a leaking velocity, plus light averaging of positions toward neighbours.
- **Background.**
  - The control `5c30` (the original setup) has a held-out fit of 0.115.
  - It drifts steadily over 512 ticks, from 0.116 at 64 ticks to 0.207 at 512.
  - Morphogen channels (hidden channels only) did not fix the drift; spreading made it worse.
- **Independent variable.** Motion smoothing, off (`5c30`) vs on, with both parts together:
  - **Momentum 0.8.** Each cell keeps a velocity, v ← 0.8·v + 0.2·move, and moves by v. Its top speed stays 0.6
    per tick. The velocity lives in 3 extra columns that the rule neither reads nor writes; splits average it.
  - **Position smoothing 0.1.** After moving, each cell goes 0.1 of the way to its neighbours' mean position.
- **H₁.** The treatment's held-out mean fit is at least 0.01 lower than `5c30`'s (≤ 0.105). This is the primary
  test, the same as the earlier experiments.
- **H₂ (stability).** The treatment's fit after 512 ticks is at least 0.02 lower than `5c30`'s (≤ 0.187).
- **H₀.** Neither.
- **Dependent variables.**
  - *Primary:* held-out mean fit (`eval_heldout.py`, 256 starts, seed 777), Welch's t-test.
  - *Co-primary:* the stability fit at 512 ticks, with its 64-tick curve.
  - *Secondary:* shaped share, rough start, long run, longest edge, training curve.
- **Prediction.**
  - H₁ supported: ≤ 0.105, p < 0.025 (two tests, α = 0.05 / 2).
  - H₂ supported: ≤ 0.187, p < 0.025.

## 2. Design

| arm | run | momentum | smoothing | steps | seed |
|---|---|--:|--:|--:|---|
| control | `5c30` (done) | 0 | 0 | 1500 | 0x5c30 |
| treatment | (run id) | 0.8 | 0.1 | 1500 | run id |

- **Everything else as in `5c30`.**
- **Other settings.** `--no-stall-stop`; checkpoint `best_path`.
- **Budget.** About 15–20 min of training, plus about 4 min of evaluation.
- **Confounds.**
  - One seed.
  - Position smoothing shrinks a mesh a little each tick, which the cells must push against.
  - Both parts change together, so a result cannot be split between them.
- **Process.** No pilot.
