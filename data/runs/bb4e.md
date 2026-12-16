# Run bb4e — shared-B architecture from scratch — reached 0.62

**Verdict:** A fresh curriculum run of the shared-B architecture (lr 1e-3) reached only 0.617 at step 420; case 11 lagged (0.52). Kept as the parent of `99cf` and `73ab`.

| | |
|---|---|
| run | `bb4e` (job `5777d21e`) |
| name | Shared B · from scratch |
| family | V3 variant — shared B channel (v17 / v18) |
| last updated | 2026-12-08 |
| status | stopped at step 440 / 2000 |
| best training cases | 0.5781 |
| started from | fresh waveguide router |
| continued by | `99cf` |
| architecture | `config_plus_run_ca_sink_shared_v17` · 17,694 parameters |
| best checkpoint | `route_bb4e_gen420_0.6172_cov0.308.pt` (18 saved) |

## 1. Question

Does sharing B's channel weights, without CA decay or run-time θ, learn the random-layout switch from scratch?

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

**Test sets.** During training, 128 held-out episodes (64 random layouts × cases 10 and 11, seed `HELDOUT_SEED`) were scored every 10 steps and used to pick checkpoints. The fresh test (`scripts/eval_fresh.py`) uses 1024 episodes drawn with seed 777, never used for training or selection. **The current code cannot load v17 / v18 checkpoints** (`routing_model_from_blob` accepts only v14, v15_lean and v16), so this family has no fresh-seed test; only the training held-out numbers below exist.

## 3. Results

### Learning curve (training held-out cases)

| step | cases | case 10 | case 11 | coverage |
|--:|--:|--:|--:|--:|
| 1 | 0.148 | 0.14 | 0.16 | 0.02 |
| 40 | 0.289 | 0.41 | 0.17 | 0.05 |
| 90 | 0.297 | 0.44 | 0.16 | 0.05 |
| 130 | 0.266 | 0.44 | 0.09 | 0.05 |
| 180 | 0.297 | 0.52 | 0.08 | 0.05 |
| 220 | 0.141 | 0.12 | 0.16 | 0.12 |
| 260 | 0.062 | 0.00 | 0.12 | 0.25 |
| 310 | 0.516 | 0.50 | 0.53 | 0.28 |
| 350 | 0.219 | 0.22 | 0.22 | 0.30 |
| 400 | 0.594 | 0.98 | 0.20 | 0.31 |
| 440 | 0.578 | 0.92 | 0.23 | 0.39 |

First step at or above a level: 0.5 → step 310 · 0.75 → never · 0.9 → never · 0.95 → never · 0.99 → never · 1 → never.

0.15–0.30 during the fixed stage, then 0.05–0.62 in the random stage, which started early after 20 solved steps in a row.

### Best checkpoint — training held-out set

`route_bb4e_gen420_0.6172_cov0.308.pt`:

| metric | value |
|---|--:|
| cases fully correct | 0.617 |
| balanced accuracy (per output) | 0.801 |
| P correct | 0.781 |
| S correct | 0.820 |
| case 10 | 0.719 |
| case 11 | 0.516 |
| layouts with every case right | 0.375 |
| coverage (lit fraction) | 0.308 |
| latency (ticks) | 68.3 |
| weakest firing peak | 0.004 |
| strongest silent peak | 0.085 |
| BCE | 0.422 |

## 4. Discussion

Progress was slow and noisy at lr 1e-3; the run was continued from gen 420 rather than left to finish.

**Limitations.**

- No fresh-seed test: the current code cannot load this architecture, so the training held-out set (128 episodes, also used for checkpoint selection) is all there is.
- Stopped at step 440 of 2000; the rest of the schedule was not run.
- One run and one seed, without a matched control.

## 5. Conclusion and next experiment

Learnable but slow from scratch.

**Next:** Continue at lr 3e-4 (`99cf`).

---

*Written 2026-12-15 from the run's job file, log, checkpoints and eval files. The tables refresh if this note is regenerated; the prose does not.*
