# Run cfcb — 7fae + lateral inhibition — 1.0 in 30 steps

**Verdict:** Adding conductance-based lateral inhibition (shunt 0.25 × neighbours' activity) reached 1.000 on the training held-out set by step 30 (coverage 0.20), but that does not hold on fresh layouts. On the fresh held-out test (seed 777, n = 1024, gen 50), **94.4%** of episodes were fully correct (95% CI 92.9–95.7).

| | |
|---|---|
| run | `cfcb` (job `62af71e5`) |
| name | Lateral inhibition |
| family | V3 — learned CA switch on a resistive medium |
| last updated | 2026-12-10 |
| status | stopped at step 50 / 2000 |
| best training cases | 1 |
| started from | `7fae` — route_7fae_gen250_0.9922_cov0.250.pt |
| continued by | — |
| architecture | `config_plus_run_ca_sink_resistive_v14` · 17,743 parameters |
| best checkpoint | `route_cfcb_gen50_1.0000_cov0.197.pt` (5 saved) |

## 1. Question

Does lateral inhibition in the medium sharpen the switch's outputs?

## 2. Methods

Two neural cellular automata set the per-cell conductance *g* and damping θ of a fixed resistive medium on a torus, u′ = inflow / (inflow + 1 + leak·θ). A configuration CA runs for 128 ticks while beacons mark the ports; a run CA then corrects A's field every tick for the 96 routing ticks. Task: case 10 (A on, B off) → P active, S quiet; case 11 (A and B on) → S active, P quiet. A, B, P and S are placed at random in each layout (or on one fixed layout during a curriculum's first stage). Trained with exact gradients and class-balanced BCE.

| setting | value |
|---|---|
| layout | `random` |
| grid | `64x64` |
| hidden | `16` |
| warmup | `128` |
| route | `96` |
| steps | `2000` |
| batch | `16` |
| lr | `0.0001 (warmup 50 steps, optimizer restored)` |
| sharpness | `12` |
| gradients | `exact` |
| loss | `class-balanced BCE` |
| fn_weight | `2` |
| train_cases | `active(2)` |
| default_g | `0.65` |
| a_init_g | `0.4` |
| shunt_k | `0.25*sum_neigh(u) (conductance-based lateral inhibition, E_inh=0)` |

**Test sets.** During training, 128 held-out episodes (64 random layouts × cases 10 and 11, seed `HELDOUT_SEED`) were scored every 10 steps and used to pick checkpoints. The fresh test (`scripts/eval_fresh.py`) uses 1024 episodes drawn with seed 777, never used for training or selection.

## 3. Results

### Learning curve (training held-out cases)

| step | cases | case 10 | case 11 | coverage |
|--:|--:|--:|--:|--:|
| 1 | 0.922 | 0.84 | 1.00 | 0.17 |
| 10 | 0.938 | 0.88 | 1.00 | 0.17 |
| 20 | 0.992 | 1.00 | 0.98 | 0.19 |
| 30 | 1.000 | 1.00 | 1.00 | 0.19 |
| 40 | 1.000 | 1.00 | 1.00 | 0.19 |
| 50 | 1.000 | 1.00 | 1.00 | 0.20 |

First step at or above a level: 0.5 → step 1 · 0.75 → step 1 · 0.9 → step 1 · 0.95 → step 20 · 0.99 → step 20 · 1 → step 30.

0.92 at step 1 (the medium change costs some accuracy at first), 0.99 at step 20, 1.000 at steps 30–50; coverage fell to 0.197.

### Best checkpoint — training held-out set

`route_cfcb_gen50_1.0000_cov0.197.pt`:

| metric | value |
|---|--:|
| cases fully correct | 1.000 |
| balanced accuracy (per output) | 1.000 |
| P correct | 1.000 |
| S correct | 1.000 |
| case 10 | 1.000 |
| case 11 | 1.000 |
| layouts with every case right | 1.000 |
| coverage (lit fraction) | 0.197 |
| latency (ticks) | 61.8 |
| weakest firing peak | 0.075 |
| strongest silent peak | 0.036 |
| BCE | 0.013 |

### Evaluations (fresh seed 777, 95% Wilson intervals)

**Held-out**

| eval | gen | n | cases | case 10 | case 11 |
|---|--:|--:|--:|--:|--:|
| held-out | 50 | 1024 | 94.4% [92.9–95.7] | 100.0% [99.3–100.0] | 88.9% [85.9–91.3] |

## 4. Discussion

Inhibition changes the medium, so the start dipped, and the model reached a perfect training held-out score within 30 steps. **The fresh test does not confirm it:** gen 50 scores 94.4% against `7fae` gen 250's 99.5%, and case 11 (divert) drops to 88.9%. The 1.000 was the small training held-out set (128 episodes, also used for checkpoint selection) flattering a checkpoint that was still adapting to the new medium.

**Limitations.**

- Only 50 steps after changing the medium.
- Stopped at step 50 of 2000; the rest of the schedule was not run.
- One run and one seed, without a matched control.

## 5. Conclusion and next experiment

With 50 steps of adaptation, lateral inhibition makes the switch worse on fresh layouts, not better.

**Next:** Run it longer before judging inhibition, and compare on the fresh test, not the training held-out score.

---

*Written 2026-12-15 from the run's job file, log, checkpoints and eval files. The tables refresh if this note is regenerated; the prose does not.*
