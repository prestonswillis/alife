# gentle-random — preregistered plan (2026-12-17, before any result)

## 1. Hypothesis

**Question.** Did the medium-free CA lose its wave on random layouts because the curriculum switched abruptly,
or because without a medium it can't keep transport working once layouts vary?

Follows `no-medium-3k`: arm N (`81f0`, the NCPU-style medium-free CA) learned a self-sustaining front on its
fixed layout after ~950 steps (training accuracy 1.0, held-out 30% at step 1,450), then lost it within ~100
steps of the switch to 100% random layouts at full learning rate (cells with channel 0 > 0: 43% → 1–3%; back
to the case-blind loss of ~0.99 to step 3,000).

- **H₁ (the switch was the cause):** started from `81f0`'s step-1,450 checkpoint and moved to random layouts
  gently, the CA keeps its wave and improves on new layouts.
- **H₀ (the medium is needed for random layouts):** it still loses its wave, or keeps it without improving.
- **Independent variable:** the transition. `81f0` went 100% fixed → 100% random in one step at lr 1e-4; this
  run mixes batches (8 of 16 episodes on the fixed layout at step 1, falling linearly to 0 by step 750, then
  all random) at lr 3e-5.
- **Primary metric:** held-out cases on 1,024 fresh episodes (seed 777), best checkpoint by the pipeline's rule.
- **Secondary:** wave kept or lost (share of cells with channel 0 > 0 in the training held-out, logged as
  `cov`; `81f0` had 0.31–0.43 with its wave, 0.01–0.03 without); case 10 / case 11; layouts solved; training
  held-out curve.
- **Prediction:** H₁ supported if `cov` stays ≥ 0.1 throughout and held-out cases has a lower Wilson bound
  > 30% (above the case-blind level and above the warm start's 30%). H₀ supported if `cov` falls below 0.05
  (collapse) or held-out stays ≤ 30%. Otherwise inconclusive.
- **Held fixed:** the NCPU-style model and loss of `81f0` (hard clamp, its weights), batch 16, 96 evaluation
  ticks, 50-step lr warm-up, gradient clipping 1.0, held-out every 10 steps on the same 128 episodes.
- **Confounds:** one seed; the warm start's own held-out (30%) is mostly one-output patterns; a lower lr also
  slows learning, so "kept but flat" may need more steps.

## 2. Design

| run | start | steps | layouts | lr |
|---|---|---|---|---|
| new | `81f0` step 1,450 (weights) | 1,500 | mixed: fixed share 50% → 0% over steps 1–750, then random | 3e-5 |

Reference (no training): `81f0`'s step-1,450 checkpoint and its pipeline-selected checkpoint, evaluated on
the same 1,024 episodes. Budget ≈ 35–45 min training (sharing the GPU with `63ef`), ≈ 3 min evaluation.
