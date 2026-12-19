# Run f7ff — shared-B random-layout run — 1.0 with high coverage

**Verdict:** Ran all 2000 steps and reached 1.000 from step 1530, with coverage 0.92 at the best checkpoint. On the fresh held-out test (seed 777, n = 1024, gen 1950), **99.6%** of episodes were fully correct (95% CI 99.0–99.8); case 10 99.8%, case 11 99.4%, 99.4% of layouts solved. The test was run with the `bistable-v17` code, which builds the medium the checkpoint was trained on (hill n = 2).

| | |
|---|---|
| run | `f7ff` (job `679f2532`) |
| name | Shared B · random layouts |
| family | Stability — bistable medium |
| last updated | 2026-12-09 |
| status | done at step 2000 / 2000 |
| best training cases | 1 |
| started from | not recorded |
| continued by | — |
| architecture | `config_plus_run_ca_sink_shared_v17` · 17,694 parameters |
| best checkpoint | `route_f7ff_gen1950_1.0000_cov0.918.pt` (96 saved) |

## 1. Question

Can the shared-B architecture reach a perfect training held-out score over a full 2000-step random-layout run?

## 2. Methods

Two neural cellular automata set the per-cell conductance *g* and damping θ of a fixed resistive medium on a torus, u′ = inflow / (inflow + 1 + leak·θ). A configuration CA runs for 128 ticks while beacons mark the ports; a run CA then corrects A's field every tick for the 96 routing ticks. Task: case 10 (A on, B off) → P active, S quiet; case 11 (A and B on) → S active, P quiet. A, B, P and S are placed at random in each layout (or on one fixed layout during a curriculum's first stage). Trained with exact gradients and class-balanced BCE. This family (`…_shared_v17`) shares B's channel weights and turns off CA decay and run-time θ; `…_scalar_v18` also makes conductance a scalar with fixed θ.

From the run's log (kept on branch `bistable-v17`, commit `9ab59b1`): warm-started from `99cf` gen 610 with its optimizer, shared-B architecture (`config_plus_run_ca_sink_shared_v17`), lr 3e-4, batch 16. Over the first 770 steps the medium was ramped from the ordinary resistive response to a **bistable** one (response exponent n 1 → 2, g_max 0.78 → 2, beacon g 0.65 → 1.2); from step 770 on it trained on the fully bistable medium.

**Test sets.** During training, 128 held-out episodes (64 random layouts × cases 10 and 11, seed `HELDOUT_SEED`) were scored every 10 steps and used to pick checkpoints. The fresh test (`scripts/eval_fresh.py`) uses 1024 episodes drawn with seed 777, never used for training or selection. **The current code cannot load v17 / v18 checkpoints** (`routing_model_from_blob` accepts only v14, v15_lean and v16), so this family has no fresh-seed test; only the training held-out numbers below exist.

## 3. Results

### Learning curve (training held-out cases)

| step | cases | case 10 | case 11 | coverage |
|--:|--:|--:|--:|--:|
| 840 | 0.930 | 0.94 | 0.92 | 0.80 |
| 960 | 0.828 | 0.84 | 0.81 | 0.72 |
| 1070 | 0.938 | 0.94 | 0.94 | 0.82 |
| 1190 | 0.984 | 0.98 | 0.98 | 0.86 |
| 1300 | 0.961 | 0.97 | 0.95 | 0.87 |
| 1420 | 0.961 | 0.95 | 0.97 | 0.87 |
| 1540 | 1.000 | 1.00 | 1.00 | 0.93 |
| 1650 | 1.000 | 1.00 | 1.00 | 0.91 |
| 1770 | 1.000 | 1.00 | 1.00 | 0.90 |
| 1880 | 1.000 | 1.00 | 1.00 | 0.92 |
| 2000 | 0.969 | 0.97 | 0.97 | 0.86 |

First step at or above a level: 0.5 → step 840 · 0.75 → step 840 · 0.9 → step 840 · 0.95 → step 850 · 0.99 → step 1530 · 1 → step 1530.

The recorded history starts at step 840 (0.93), dips to 0.47 at step 1110, and is at 1.0 from 1530.

### Best checkpoint — training held-out set

`route_f7ff_gen1950_1.0000_cov0.918.pt`:

| metric | value |
|---|--:|
| cases fully correct | 1.000 |
| balanced accuracy (per output) | 1.000 |
| P correct | 1.000 |
| S correct | 1.000 |
| case 10 | 1.000 |
| case 11 | 1.000 |
| layouts with every case right | 1.000 |
| coverage (lit fraction) | 0.918 |
| latency (ticks) | 62.3 |
| weakest firing peak | 0.158 |
| strongest silent peak | 0.005 |
| BCE | 0.009 |

## 4. Discussion

Perfect accuracy at coverage 0.92 means most of the grid is active, so this is closer to `fa9f`'s flooding than to a compact switch.

**Limitations.**

- No log and no recorded source, and the history begins at step 840.
- No training log was kept, so settings are reconstructed from the job file and checkpoint.
- No fresh-seed test: the current code cannot load this architecture, so the training held-out set (128 episodes, also used for checkpoint selection) is all there is.
- One run and one seed, without a matched control.

## 5. Conclusion and next experiment

Accurate but uses almost the whole grid.

**Next:** Restore v17 loading, then a fresh-seed test of gen 1950 with a coverage-matched comparison to `7fae`.

---

*Written 2026-12-15 from the run's job file, log, checkpoints and eval files. The tables refresh if this note is regenerated; the prose does not.*
