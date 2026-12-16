# Run cbc4 — scalar-conductance switch from scratch

**Verdict:** From scratch, the scalar-conductance version peaked at 59% of cases (19% of layouts); the same medium reached 92% when converted from a trained switch (`361a`).

| | |
|---|---|
| run | `cbc4` (job `58caeb89`) |
| name | Scalar medium · from scratch |
| family | V3 variant — shared B channel (v17 / v18) |
| last updated | 2026-12-08 |
| status | stopped at step 290 / 2000 |
| best training cases | 0.5938 |
| started from | fresh waveguide router |
| continued by | — |
| architecture | `config_plus_run_ca_sink_scalar_v18` · 17,575 parameters |
| best checkpoint | `route_cbc4_gen290_0.5938_cov0.207.pt` (12 saved) |

## 1. Question

Can the simpler medium, with one conductance per cell, learn the switch from scratch?

## 2. Methods

Two neural cellular automata set the per-cell conductance *g* and damping θ of a fixed resistive medium on a torus, u′ = inflow / (inflow + 1 + leak·θ). A configuration CA runs for 128 ticks while beacons mark the ports; a run CA then corrects A's field every tick for the 96 routing ticks. Task: case 10 (A on, B off) → P active, S quiet; case 11 (A and B on) → S active, P quiet. A, B, P and S are placed at random in each layout (or on one fixed layout during a curriculum's first stage). Trained with exact gradients and class-balanced BCE. This family (`…_shared_v17`) shares B's channel weights and turns off CA decay and run-time θ; `…_scalar_v18` also makes conductance a scalar with fixed θ.

| setting | value |
|---|---|
| layout | `curriculum` |
| grid | `64x64` |
| hidden | `16` |
| warmup | `128` |
| route | `96` |
| steps | `2000` |
| batch | `16` |
| lr | `0.001 (warmup 50 steps, optimizer fresh)` |
| sharpness | `12` |
| gradients | `exact` |
| loss | `class-balanced BCE` |
| fn_weight | `2` |
| train_cases | `active(2)` |
| curriculum | `fixed:50%->random (or after 20 solved steps in a row)` |
| default_g | `0.65` |
| a_init_g | `0.4` |
| decay | `False` |
| run_theta | `False` |
| b_shared | `True` |
| theta_fixed | `0.35` |

**Test sets.** During training, 128 held-out episodes (64 random layouts × cases 10 and 11, seed `HELDOUT_SEED`) were scored every 10 steps and used to pick checkpoints. The fresh test (`scripts/eval_fresh.py`) uses 1024 episodes drawn with seed 777, never used for training or selection. **The current code cannot load v17 / v18 checkpoints** (`routing_model_from_blob` accepts only v14, v15_lean and v16), so this family has no fresh-seed test; only the training held-out numbers below exist.

## 3. Results

### Learning curve (training held-out cases)

| step | cases | case 10 | case 11 | coverage |
|--:|--:|--:|--:|--:|
| 1 | 0.234 | 0.28 | 0.19 | 0.09 |
| 30 | 0.312 | 0.44 | 0.19 | 0.08 |
| 60 | 0.320 | 0.47 | 0.17 | 0.08 |
| 90 | 0.328 | 0.48 | 0.17 | 0.08 |
| 120 | 0.305 | 0.47 | 0.14 | 0.07 |
| 140 | 0.367 | 0.70 | 0.03 | 0.11 |
| 170 | 0.234 | 0.27 | 0.20 | 0.08 |
| 200 | 0.219 | 0.23 | 0.20 | 0.10 |
| 230 | 0.156 | 0.17 | 0.14 | 0.13 |
| 260 | 0.055 | 0.03 | 0.08 | 0.16 |
| 290 | 0.594 | 1.00 | 0.19 | 0.21 |

First step at or above a level: 0.5 → step 290 · 0.75 → never · 0.9 → never · 0.95 → never · 0.99 → never · 1 → never.

Best 0.594 of cases at step 290 (19% of layouts), after the curriculum moved to random layouts.

### Best checkpoint — training held-out set

`route_cbc4_gen290_0.5938_cov0.207.pt`:

| metric | value |
|---|--:|
| cases fully correct | 0.594 |
| balanced accuracy (per output) | 0.734 |
| P correct | 0.688 |
| S correct | 0.781 |
| case 10 | 1.000 |
| case 11 | 0.188 |
| layouts with every case right | 0.188 |
| coverage (lit fraction) | 0.207 |
| latency (ticks) | 58.7 |
| weakest firing peak | 0.000 |
| strongest silent peak | 0.072 |
| BCE | 0.520 |

## 4. Discussion

The simpler medium can hold a switch, as `361a` shows, but finding one from scratch was much harder.

**Limitations.**

- No fresh-seed test: the current code cannot load this architecture, so the training held-out set (128 episodes, also used for checkpoint selection) is all there is.
- Stopped at step 290 of 2000; the rest of the schedule was not run.
- One run and one seed, without a matched control.

## 5. Conclusion and next experiment

For this medium a warm start mattered more than the architecture.

**Next:** Convert a trained switch instead (`361a`).

---

*Written 2026-12-15 from the run's job file, log, checkpoints and eval files. The tables refresh if this note is regenerated; the prose does not.*
