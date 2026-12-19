# rd-medium — preregistered plan (2026-12-16, before any result)

## 1. Hypothesis

**Question.** Can the learned switch compute on an excitable reaction-diffusion medium instead of the soft resistive medium?

- **H₁:** the reaction-diffusion (RD) arm learns the switch: held-out cases ≥ 10% and no more than 10 points below the resistive arm.
- **H₀:** the RD arm stays at chance (held-out cases < 10%), or falls more than 10 points below the resistive arm.
- **Independent variable:** `medium` — control `resistive` (u' = inflow / (inflow + 1 + θ)), treatment `reaction_diffusion` (FitzHugh–Nagumo: u' = u + dt(D·Σ g_d (u_d − u) + k u(1−u)(u − (θ − 0.3)) − r), r' = r + dt·ε(u − r); D 0.8, k 8, ε 0.05, dt 0.25, 4 Euler steps per tick). Same learned fields (g diffusion, θ threshold), same readout.
- **Primary dependent variable:** held-out `cases` (fraction of episodes with every output right) on 1024 fresh random-layout episodes, seed 777, best checkpoint by training held-out.
- **Secondary:** case10 / case11, layouts solved, training curve (best training held-out, step first reaching 0.3), coverage.
- **Prediction:** support = RD cases ≥ 0.10 and (resistive − RD) ≤ 10 pts. Refute = RD < 0.10, or RD more than 10 pts below with p < 0.05.
- **Controls held fixed:** all `main.py --train` defaults (grid 64, batch 16, lr 3e-4, warmup 128, route 96, curriculum 50% fixed → random, fn_weight 2), steps 300, both fresh.
- **Confounds:** one seed per arm (seed = run id, differs between arms); RD costs 2.3× per step (equal steps, not equal wall-clock); RD starts with A flooding the grid (cov 0.97) where resistive starts dark (0.015); RD constants hand-tuned once for gating, not optimised; the readout threshold (0.05) was tuned for the resistive medium.

## 2. Design

Training manipulation, one arm each.

| arm | medium | steps | start |
|---|---|---|---|
| control | resistive | 300 | fresh |
| treatment | reaction_diffusion | 300 | fresh |

**Budget:** ~55–60 min (arms in parallel on the GPU) + ~4 min held-out evals.

**Analysis:** `whatif.py compare` (Wilson 95% intervals, two-proportion z-test, α = 0.05) on cases and case11; learning curves from the job files.

## Deviation (2026-12-16, after the treatment's first 140 steps; control untouched)

The first treatment arm, run `398c` (D 0.8, θ shift 0.3), flooded: A lit 97% of the grid from step 1, both outputs fired in every case, and held-out cases stayed 0.000 with a flat loss through step 140. Its starting wiring (g ≈ 0.4) was well above the propagation threshold, so no small change in g or θ could stop a wave. It was stopped at step 140 and kept as a record.

The treatment was relaunched with D 0.7 and θ shift 0.25 (all else the same), chosen so a fresh model starts at the edge of propagation: ~34% coverage, ~1/4 of outputs firing, gradients on the configuration heads ~9× the resistive model's. Settings further below the edge (shift 0.22) start dark with gradients ~10⁴× smaller. These constants were chosen from the untrained model's start, not from any training result of the new arm. The hypotheses, metric, threshold and control arm are unchanged.
