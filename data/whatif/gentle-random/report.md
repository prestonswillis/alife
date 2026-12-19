# What if the medium-free CA moved to random layouts gently?

**Verdict:** not supported — a gentle move did not keep the wave. Started from `81f0`'s working wave and moved to random layouts over 750 steps at a third of the learning rate, the CA still lost most of its wave within 100 steps (cells with channel 0 above zero 31% → 5%, then 3–4%), lost its fixed-layout solution, and ended at 23.5% on 1,024 fresh episodes (95% CI 21.0–26.2%), the case-blind level. This is consistent with H₀: without a medium the CA can't keep transport working once layouts vary, at least by this route.

| | |
|---|---|
| run | `fe5b` (job `6cd3151c`) |
| name | Gentle move · no medium |
| experiment | `gentle-random` |
| compared with | `81f0` (same start, abrupt switch) |
| status | done, 1,500 / 1,500 steps |
| checkpoint (pipeline's rule) | `route_fe5b_gen10_0.3359_cov0.300.pt` — step 10, essentially the warm start |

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

## 2. Methods

| run | start | steps | layouts | lr |
|---|---|---|---|---|
| new | `81f0` step 1,450 (weights) | 1,500 | mixed: fixed share 50% → 0% over steps 1–750, then random | 3e-5 |

Reference (no training): `81f0`'s step-1,450 checkpoint and its pipeline-selected checkpoint, evaluated on
the same 1,024 episodes. Budget ≈ 35–45 min training (sharing the GPU with `63ef`), ≈ 3 min evaluation.

Evaluation: `scripts/eval_fresh.py`, 1,024 episodes, seed 777, on the pipeline-selected checkpoint (step 10) and the final one (step 1,500). Statistics: Wilson 95% intervals. Transport check: on one fixed and two random layouts, cells whose channel 0 differs by > 0.05 between cases 10 and 11 at the last tick (how far B's signal reaches) and P's disc mean in each case.

## 3. Results

### Held-out, 1,024 fresh episodes

| checkpoint | cases | case 10 | case 11 | layouts solved |
|---|--:|--:|--:|--:|
| `81f0` step 1,450 (the warm start) | 30.0% [27.3–32.9] | 6.1% | 53.9% | 2.0% |
| `fe5b` step 10 (selected) | 35.4% [32.6–38.4] | 2.9% | 68.0% | 1.6% |
| `fe5b` step 1,500 (final) | 23.5% [21.0–26.2] | 9.2% | 37.9% | 1.2% |

Reference points for a model that can't tell the cases apart: one output always on scores 50% (one case right), random outputs 25% of cases and 6.25% of layouts. The selected checkpoint's 35.4% is the one-output pattern (case 11 68%, case 10 3%), not discrimination.

### The wave during training (training held-out, random layouts)

| step | fixed share of batch | loss | held-out cases | cells with channel 0 > 0 |
|---|--:|--:|--:|--:|
| 1 | 50% | 0.84 | 30.5% | 0.31 |
| 100 | 43% | 0.93 | 8.6% | **0.05** |
| 400 | 25% | 0.90 | 38.3% (case 10 73%, case 11 3%) | 0.05 |
| 700 | 0% | 0.99 | 39.8% (case 10 80%, case 11 0%) | 0.04 |
| 1,000 | 0% | 0.95 | 37.5% | 0.04 |
| 1,500 | 0% | 1.03 | 15.6% | 0.04 |

### Transport (last tick)

| checkpoint | fixed layout: B's reach · P in case 10 / 11 | random layout: B's reach · P in case 10 / 11 |
|---|---|---|
| `81f0` step 1,450 | 2,678 cells, 40 away · **+0.93 / −0.99** | 2,968 cells, 42 away · −0.17 / −0.01 |
| `fe5b` step 100 | 711 cells, 34 away · +0.73 / −0.81 | 858 cells, 34 away · −0.05 / −0.14 |
| `fe5b` step 1,500 | 422 cells, 29 away · +0.09 / −0.23 | 397 cells, 26 away · +0.01 / −0.00 |

## 4. Discussion

**H₁ is not supported; the result is consistent with H₀.** The prediction required the wave to stay (cells above zero ≥ 0.1 throughout) and held-out to rise clearly above 30%; the wave fell to 0.05 by step 100 and held-out ended at 23.5%.

**What the transport check adds.** Even at the warm start, B's signal already crossed random layouts (≈2,970 cells, 42 away) — but P did not respond to it there (−0.17 / −0.01). So the CA's problem on random layouts was never only reach: its front carried B's bit to wherever P happened to be on the fixed layout, and the gating that turns that into the right answer at P and S was tied to that one geometry. Once random layouts entered the batches, the gradient shrank the front (2,678 → 711 → 422 cells changed) rather than generalising it, and the fixed-layout answer faded with it (P +0.93 / −0.99 → +0.09 / −0.23). Lowering the learning rate and mixing in the fixed layout slowed none of this noticeably: most of the loss happened in the first 100 steps, with 43–50% of each batch still on the fixed layout.

**Why the medium matters here.** In the switch the medium carries every input's signal everywhere whatever the CA does, so random layouts change only what the CA must gate, never whether there is a signal to gate. The medium-free CA has to make its own transport and keep it while learning the gating; random layouts make the transport costly before the gating pays off, and gradient descent removes it.

**Alternatives and limits.** One seed and one way of moving gently; a warm start from a solution so tied to one geometry may be a poor starting point (a fresh run trained on a mix from the start, or a distance curriculum, could do better); lr 3e-5 slows any recovery; the batch is 16. The ideal comparison — the switch with its medium at the same 3,000 steps (`63ef`, arm M of `no-medium-3k`) — is still training.

## 5. Conclusion and next experiment

A gentle move from fixed to random layouts did not save the medium-free CA's wave: it lost transport within 100 steps, with half of its training still on its fixed layout, and ended at the case-blind level on new layouts. Together with `81f0`'s abrupt switch and the 300-step arms, this is consistent with the medium being needed for random layouts in this setting — what the medium supplies is transport that the CA can't unlearn. The most informative next result is already running: whether the switch with its medium (`63ef`) learns random layouts at the same 3,000-step budget. A stronger test of necessity, if wanted: a medium-free CA trained on random layouts from the start with a distance curriculum (P and S near A and B, widening), two seeds.
