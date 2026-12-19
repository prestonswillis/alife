# Run 1c49 — neural CA steering a Gray-Scott medium

**Verdict:** not supported — the trained NCA placed the pattern on 8.8% of 1,024 fresh held-out episodes (95% CI 7.2–10.7%), short of the preregistered 50%; the stopped pilot `268d` did best at 30.6% (27.8–33.5%). Both learned the easy half: clear the medium outside the disc.

| | |
|---|---|
| run | `1c49` (job `46e0a9d5`) |
| name | NCA on Gray-Scott |
| experiment | `rd-nca` · treatment arm |
| compared with | the medium alone, the untrained NCA, an oracle told the disc; pilot `268d` |
| status | done at step 1,000 / 1,000 |
| best checkpoint | `rdnca_1c49_gen125_0.0781.pt` (step 125) |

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

## 2. Methods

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

**This run:** hidden state bounded to [−3, 3], balanced loss (disc and rest weighted equally), lr 1e-3, 1,000 steps, seed 0x1c49. Checkpoint = best on the 64-episode training held-out set (step 125). **Evaluation:** 1,024 episodes from a spot bank the medium formed with seed 777 (never used in training), random shift, flip and beacon position (episode seed 777); the same episodes for every arm. **Statistics:** Wilson 95% intervals, two-proportion z-test, α = 0.05, uncorrected.

**Deviation** (from plan.md, written before this run started): (2026-12-16, after the first run; references and success rule unchanged)

The first run, `268d`, reached 39% held-out success at step 100, then collapsed: at steps 125–200 it cleared
the disc too (inside ≈ 0), and from step 225 it drove the medium into a uniform high-v state (outside = 100%),
where the loss stopped changing. It was stopped at step 450 and kept as a pilot. Two stability fixes,
chosen before the new run started: the NCA's hidden state is bounded to [−3, 3], and the loss weights the disc
and the rest equally (the disc is ~15% of the grid, so wiping it out cost little). Learning rate 1e-3 instead of
2e-3. Everything else as above; the primary metric, threshold and references are unchanged.

## 3. Results

### Primary: held-out success (1,024 episodes)

| controller | success | 95% CI | spots inside (rel. to the medium's own) | cells in spots outside |
|---|--:|--:|--:|--:|
| **trained NCA, `1c49`** (step 125) | **8.8%** | 7.2–10.7% | 0.14 | 0.02% |
| trained NCA, pilot `268d` (step 100) | 30.6% | 27.8–33.5% | 0.38 | 0.09% |
| medium alone | 0.0% | 0.0–0.4% | 1.01 | 19.7% |
| untrained NCA | 0.0% | 0.0–0.4% | 1.01 | 19.7% |
| oracle told the disc | 98.7% | 97.8–99.3% | 1.15 | 0.00% |

z-tests: `1c49` vs the medium alone z = 9.7, p ≈ 3e-22; `268d` vs the medium alone z = 19.2, p ≈ 2e-82; `268d` vs `1c49` z = 12.4, p ≈ 3e-35; oracle vs `268d` z = 32.2.

### Training curves (64-episode training held-out, every 25 steps)

- **`1c49`:** success 0.000 → 0.078 (step 125, best) → 0.03–0.05 through step 450 → 0.000–0.016 from step 800. The disc's spot density fell to 0.04 by step 50 and never rose above 0.15; outside stayed ≤ 0.2% from step 25 on. No collapse into a filled medium.
- **`268d`** (pilot, unbounded hidden state, unbalanced loss, lr 2e-3): 0.156 (step 50) → **0.391** (step 100) → 0.000 from step 125 (the disc cleared too) → from step 225 the medium filled (outside 100%) and training stalled; stopped at step 450.

![pilot 268d, held-out episode 1, ticks 0 → 192](../whatif/rd-nca/pilot_268d_case1.png)

## 4. Discussion

**H₁ is not supported.** Neither run reached 50%; the best interval (268d, 27.8–33.5%) is well below it. But the NCA clearly does something with the medium: both runs beat the medium alone and the untrained NCA (0%) by a wide margin, and both drive the outside of the disc to essentially no spots (0.02–0.09% of cells, from 19.7%). The oracle's 98.7% shows the task is solvable by local control of the medium, so the shortfall is in what the NCA learned, not in the medium.

**What it learned and what it didn't.** Clearing is easy: raising k by ~0.01 anywhere kills spots in ~50 steps, a uniform rule needing no spatial information. Keeping the disc is hard: the NCA must carry the beacon's position about 14 cells through its hidden state, and the spots inside must survive the cleared ring around them. In both runs the disc kept only 14–38% of its normal density, so most failures are "inside too empty", not "outside not clear". The fixes in `1c49` removed the blow-up but left it in the clear-everything basin: weighting the disc more made the medium's empty state no worse than before, yet gave no gradient out of it, since an empty disc has no spots to protect.

**Alternative explanations.** The success threshold (≥ 50% of the medium's own density) is strict for a disc only ~4–5 spots wide; one lost spot is ~20%. 192 steps may be too short for the hidden state to settle before the spots outside must be cleared. One seed per configuration; training-seed variance is likely large (268d's own curve swung 0.39 → 0.00 in 25 steps).

**Limitations.** Two runs, each a different configuration, so the 268d-vs-1c49 difference mixes the stability fixes with seed. Checkpoint selection on a 64-episode set is noisy. z-tests uncorrected.

## 5. Conclusion and next experiment

A neural CA learned to steer a self-organizing Gray-Scott medium (it reliably cleared spots where none should be), but not to place the pattern: the best run kept the disc right on 30.6% of new episodes, against 98.7% for a controller told where the disc is. The most informative next step is to separate the two sub-problems: give the NCA the disc directly (no beacon). If it then succeeds, the bottleneck is spreading the beacon's position through the hidden state, and a longer episode or a beacon-diffusion curriculum is the fix; if it still fails, the bottleneck is protecting spots inside a cleared region.
