# Run c4ca — leaky CA from scratch — stuck at 0.34 in the fixed stage

**Verdict:** After 500 steps of the fixed-layout stage it scored 0.336 on random layouts (1.6% of layouts solved). Kept as the parent of `515b`, which reached 98.4%. On the fresh held-out test (seed 777, n = 1024, gen 120), **34.4%** of episodes were fully correct (95% CI 31.5–37.3).

| | |
|---|---|
| run | `c4ca` (job `448f99bd`) |
| name | Leaky CA · stuck at 0.34 |
| family | V3 leaky CA (v16) |
| last updated | 2026-12-14 |
| status | stopped at step 500 / 2000 |
| best training cases | 0.3359 |
| started from | fresh waveguide router |
| continued by | `515b` |
| architecture | `config_plus_run_ca_sink_resistive_v16` · 17,726 parameters |
| best checkpoint | `route_c4ca_gen120_0.3594_cov0.055.pt` (17 saved) |

## 1. Question

Does the leaky-CA architecture (v16) train with the default curriculum?

## 2. Methods

Two neural cellular automata set the per-cell conductance *g* and damping θ of a fixed resistive medium on a torus, u′ = inflow / (inflow + 1 + leak·θ). A configuration CA runs for 128 ticks while beacons mark the ports; a run CA then corrects A's field every tick for the 96 routing ticks. Task: case 10 (A on, B off) → P active, S quiet; case 11 (A and B on) → S active, P quiet. A, B, P and S are placed at random in each layout (or on one fixed layout during a curriculum's first stage). Trained with exact gradients and class-balanced BCE. v16 restores CA decay (a leaky CA state) but keeps run-time θ off.

| setting | value |
|---|---|
| layout | `curriculum` |
| grid | `64x64` |
| hidden | `16` |
| warmup | `128` |
| route | `96` |
| steps | `2000` |
| batch | `16` |
| lr | `0.0003 (warmup 50 steps, optimizer fresh)` |
| sharpness | `12` |
| gradients | `exact` |
| loss | `class-balanced BCE` |
| fn_weight | `2` |
| train_cases | `active(2)` |
| curriculum | `fixed:50%->random` |
| default_g | `0.65` |
| a_init_g | `0.4` |
| arch | `[leaky-CA, no-run-θ]` |

**Test sets.** During training, 128 held-out episodes (64 random layouts × cases 10 and 11, seed `HELDOUT_SEED`) were scored every 10 steps and used to pick checkpoints. The fresh test (`scripts/eval_fresh.py`) uses 1024 episodes drawn with seed 777, never used for training or selection.

## 3. Results

### Learning curve (training held-out cases)

| step | cases | case 10 | case 11 | coverage |
|--:|--:|--:|--:|--:|
| 1 | 0.031 | 0.03 | 0.03 | 0.01 |
| 50 | 0.281 | 0.33 | 0.23 | 0.04 |
| 100 | 0.266 | 0.39 | 0.14 | 0.05 |
| 150 | 0.344 | 0.58 | 0.11 | 0.05 |
| 200 | 0.352 | 0.59 | 0.11 | 0.05 |
| 250 | 0.344 | 0.58 | 0.11 | 0.05 |
| 300 | 0.344 | 0.56 | 0.12 | 0.05 |
| 350 | 0.344 | 0.56 | 0.12 | 0.05 |
| 400 | 0.336 | 0.55 | 0.12 | 0.05 |
| 450 | 0.336 | 0.55 | 0.12 | 0.05 |
| 500 | 0.336 | 0.55 | 0.12 | 0.05 |

First step at or above a level: 0.5 → never · 0.75 → never · 0.9 → never · 0.95 → never · 0.99 → never · 1 → never.

Training loss reached 0.006 with every training case right, while random-layout held-out stayed at 0.27–0.36.

### Best checkpoint — training held-out set

`route_c4ca_gen120_0.3594_cov0.055.pt`:

| metric | value |
|---|--:|
| cases fully correct | 0.359 |
| balanced accuracy (per output) | 0.578 |
| P correct | 0.445 |
| S correct | 0.711 |
| case 10 | 0.641 |
| case 11 | 0.078 |
| layouts with every case right | 0.000 |
| coverage (lit fraction) | 0.055 |
| latency (ticks) | 70.2 |
| weakest firing peak | 0.000 |
| strongest silent peak | 0.259 |
| BCE | 3.211 |

### Evaluations (fresh seed 777, 95% Wilson intervals)

**Held-out**

| eval | gen | n | cases | case 10 | case 11 |
|---|--:|--:|--:|--:|--:|
| held-out | 120 | 1024 | 34.4% [31.5–37.3] | 59.6% [55.3–63.7] | 9.2% [7.0–12.0] |

## 4. Discussion

It solved the one fixed layout, not the switch, the same pattern as every curriculum run's fixed stage.

**Limitations.**

- Stopped at step 500 of 2000; the rest of the schedule was not run.
- One run and one seed, without a matched control.

## 5. Conclusion and next experiment

The fixed stage alone does not generalise.

**Next:** Switch to random layouts from gen 500 — done in `515b`.

---

*Written 2026-12-15 from the run's job file, log, checkpoints and eval files. The tables refresh if this note is regenerated; the prose does not.*
