# rd-nca — preregistered plan (2026-12-16, before any result)

Replaces the `rd-medium` switch attempt (runs 398c and c74e flooded): per the user, the test should not reuse
the resistive switch's assumptions. It should be a plain neural CA interacting with a reaction-diffusion medium
that already self-organizes, learning a basic task with it.

## 1. Hypothesis

**Question.** Can a neural CA steer a self-organizing reaction-diffusion medium to put its pattern where it is told?

- **Medium:** Gray-Scott (Du 1.0, Dv 0.5, dt 1, 9-point Laplacian, periodic 64×64), F 0.0367, k 0.0649. On its own it
  forms a steady spot lattice (≈ 19.6% of cells with v > 0.2) within ~1,000–2,000 steps. Raising k by 0.01 clears
  spots within ~50 steps; spots spread into empty medium only slowly.
- **NCA:** 12 hidden channels; perception = identity, Sobel x/y and Laplacian of (u, v, beacon, hidden); per-cell
  MLP (64); residual hidden update; outputs bounded local changes ΔF, Δk ∈ [−0.02, 0.02]. Starts as a do-nothing
  controller (last layer zero).
- **Task:** each episode starts from a spot pattern the medium formed on its own (random shift and flip). A beacon
  marks one point. After 192 medium steps, spots should remain inside the disc of radius 14 around the beacon and be
  gone everywhere else. The NCA sees only the beacon, not the disc.
- **H₁:** the trained NCA succeeds on ≥ 50% of fresh held-out episodes, where success = the disc keeps ≥ 50% of the
  medium's own spot density and ≤ 1% of cells outside it are in spots.
- **H₀:** success < 50%.
- **Independent variable:** the controller — trained NCA (treatment) vs none (the medium alone) and the untrained
  NCA (references). Upper reference: an oracle told the disc (Δk = +0.02 outside it, 0 inside).
- **Primary metric:** success rate on 1,024 held-out episodes (spot patterns from a separate seed, 777; fresh beacon
  positions and shifts).
- **Secondary:** inside density (relative), outside spot cover, training curve.
- **Prediction:** support = success ≥ 0.50; refute = success < 0.50 (Wilson 95% upper bound below 0.50 for a
  clear refutation).
- **Confounds/limits:** one seed (run id); one radius and grid; the oracle and success thresholds are my choices.

## 2. Design

One training arm (fresh), evaluated against references that need no training.

| arm | controller | training |
|---|---|---|
| treatment | NCA, trained | 1,000 steps, batch 8, Adam lr 2e-3 (×0.3 at 60% and 85%), per-parameter gradient normalisation |
| reference | none (medium alone) | — |
| reference | untrained NCA | — |
| reference | oracle told the disc | — |

**Loss:** MSE between 7×7-smoothed v (averaged over the last 48 steps) and the smoothed disc × the medium's own mean v,
plus a tiny control-cost term. **Checkpoint:** best on the 64-episode training held-out set (bank seed 777).
**Budget:** ~25–30 min training + ~5 min eval. **Statistics:** Wilson 95% intervals; two-proportion z-test vs the
medium alone.

## Deviation (2026-12-16, after the first run; references and success rule unchanged)

The first run, `268d`, reached 39% held-out success at step 100, then collapsed: at steps 125–200 it cleared
the disc too (inside ≈ 0), and from step 225 it drove the medium into a uniform high-v state (outside = 100%),
where the loss stopped changing. It was stopped at step 450 and kept as a pilot. Two stability fixes,
chosen before the new run started: the NCA's hidden state is bounded to [−3, 3], and the loss weights the disc
and the rest equally (the disc is ~15% of the grid, so wiping it out cost little). Learning rate 1e-3 instead of
2e-3. Everything else as above; the primary metric, threshold and references are unchanged.
