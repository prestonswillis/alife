# Plan — morphogens (preregistered 2026-12-18, before any run)

## 1. Hypothesis

- **Question.** Does giving the growing mesh a few hidden channels with fixed physics help it shape the capped
  cylinder? The physics: spreading to neighbours, leaking (fading), or both, like morphogens.
- **Background.** This is the original `mesh-grow` setup (cells move themselves).
  - The control `5c30` has a held-out mean fit of 0.115 radii and 0/256 starts under 0.1.
  - A signal travels one neighbour per tick, and only if the rule relays it.
- **The mechanism.**
  - The last 4 of 16 hidden channels are morphogens.
  - Each tick, before the rule runs, they **spread**: 4 substeps, each moving 0.5 of the way to the neighbours'
    mean.
  - Then they **leak**: multiplied by 1 − 0.05.
  - The rule reads them and writes into them like any channel.
  - With both, the decay length is about √(spread × substeps / leak) ≈ 6 neighbours, about half the mesh.
- **Arms** (one variable each, against the same control):
  - **leak:** spread 0, leak 0.05 (a leaky memory, no spreading);
  - **spread:** spread 0.5 × 4, leak 0 (diffusion, no fading);
  - **both:** spread 0.5 × 4, leak 0.05.
- **H₁ (per arm).** The arm's held-out mean fit is at least 0.01 lower than `5c30`'s (≤ 0.105).
- **H₀.** It is not.
- **Expected.** "Both" is best (positional information); "spread" helps by speeding signals; "leak" alone helps
  least.
- **Dependent variables.**
  - *Primary:* held-out mean fit (`eval_heldout.py`, 256 starts, seed 777), Welch's t-test against `5c30`.
    Three comparisons, so they are reported uncorrected and also against α = 0.05 / 3.
  - *Secondary:* shaped share (fit < 0.1), rough start, long run (does a leak make the shape settle?), triangles,
    training curve.

## 2. Design

| arm | run | morphogens | spread | leak | steps | seed |
|---|---|--:|---|--:|--:|---|
| control | `5c30` (done) | 0 | — | — | 1500 | 0x5c30 |
| leak | (run id) | 4 | 0 | 0.05 | 1500 | run id |
| spread | (run id) | 4 | 0.5 × 4 | 0 | 1500 | run id |
| both | (run id) | 4 | 0.5 × 4 | 0.05 | 1500 | run id |

- **Everything else as in `5c30`:** cylinder, cells-only scoring, ≤ 512 triangles, split at 2.0, cells move
  themselves (≤ 0.6), hidden 16, MLP 128, batch 8, lr 2e-3, ticks 40–64, noise 0.05.
- **Other settings.** `--no-stall-stop`; checkpoint `best_path`.
- **Budget.** Three arms in parallel, about 35–45 min, then about 2 min of evaluation each.
- **Confounds.** One seed per arm. The control was trained earlier, alone on the machine.
- **Process.** No pilot (per the user).
