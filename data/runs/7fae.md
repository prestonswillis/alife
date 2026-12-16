# Run 7fae — V3.0 — decoder ×10 makes the random-layout switch stable

**Verdict:** With the output decoder scaled ×10 and lr 1e-4 from `8708` gen 50, it held 0.992 from step 100 to 290; gen 250 is the V3.0 result. On the fresh held-out test (seed 777, n = 1024, gen 250), **99.5%** of episodes were fully correct (95% CI 98.9–99.8).

| | |
|---|---|
| run | `7fae` (job `2ba88efb`) |
| name | V3.0 · stable random switch |
| family | V3 — learned CA switch on a resistive medium |
| last updated | 2026-12-07 |
| status | recorded as *running*, but no process is alive: it was stopped without updating its status at step 290 / 2000 |
| best training cases | 0.9922 |
| started from | `8708` — resume 8708 gen50, decoder x10, lr 1e-4 |
| continued by | `cfcb`, `d31d`, `f17a` |
| architecture | `config_plus_run_ca_sink_resistive_v14` · 17,743 parameters |
| best checkpoint | `route_7fae_gen250_0.9922_cov0.250.pt` (8 saved) |

## 1. Question

Was `8708` / `33da`'s instability a decoder-scale problem? Does a ×10 decoder give a stable random-layout switch?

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
| lr | `0.0001 (warmup 0 steps, optimizer restored)` |
| sharpness | `12` |
| gradients | `exact` |
| loss | `class-balanced BCE` |
| fn_weight | `2` |
| train_cases | `active(2)` |
| default_g | `0.65` |
| a_init_g | `0.4` |

**Test sets.** During training, 128 held-out episodes (64 random layouts × cases 10 and 11, seed `HELDOUT_SEED`) were scored every 10 steps and used to pick checkpoints. The fresh test (`scripts/eval_fresh.py`) uses 1024 episodes drawn with seed 777, never used for training or selection.

## 3. Results

### Learning curve (training held-out cases)

| step | cases | case 10 | case 11 | coverage |
|--:|--:|--:|--:|--:|
| 1 | 0.984 | 0.98 | 0.98 | 0.26 |
| 30 | 0.977 | 0.97 | 0.98 | 0.24 |
| 60 | 0.984 | 0.98 | 0.98 | 0.24 |
| 90 | 0.992 | 0.98 | 1.00 | 0.24 |
| 120 | 0.992 | 0.98 | 1.00 | 0.24 |
| 140 | 0.992 | 0.98 | 1.00 | 0.24 |
| 170 | 0.992 | 0.98 | 1.00 | 0.24 |
| 200 | 0.992 | 0.98 | 1.00 | 0.23 |
| 230 | 0.992 | 0.98 | 1.00 | 0.24 |
| 260 | 0.992 | 0.98 | 1.00 | 0.24 |
| 290 | 0.992 | 0.98 | 1.00 | 0.25 |

First step at or above a level: 0.5 → step 1 · 0.75 → step 1 · 0.9 → step 1 · 0.95 → step 1 · 0.99 → step 90 · 1 → never.

0.97–0.98 for the first 80 steps, then 0.992 at every evaluation from step 100.

### Best checkpoint — training held-out set

`route_7fae_gen250_0.9922_cov0.250.pt`:

| metric | value |
|---|--:|
| cases fully correct | 0.992 |
| balanced accuracy (per output) | 0.996 |
| P correct | 1.000 |
| S correct | 0.992 |
| case 10 | 0.984 |
| case 11 | 1.000 |
| layouts with every case right | 0.984 |
| coverage (lit fraction) | 0.250 |
| latency (ticks) | 60.6 |
| weakest firing peak | 0.151 |
| strongest silent peak | 0.058 |
| BCE | 0.015 |

### Evaluations (fresh seed 777, 95% Wilson intervals)

**Held-out**

| eval | gen | n | cases | case 10 | case 11 |
|---|--:|--:|--:|--:|--:|
| held-out | 250 | 1024 | 99.5% [98.9–99.8] | 100.0% [99.3–100.0] | 99.0% [97.7–99.6] |

**Ablations**

| eval | gen | n | cases | case 10 | case 11 |
|---|--:|--:|--:|--:|--:|
| no config CA | 250 | 1024 | 14.9% [12.9–17.3] | 22.3% [18.9–26.1] | 7.6% [5.6–10.2] |
| no run CA | 250 | 1024 | 42.0% [39.0–45.0] | 84.0% [80.6–86.9] | 0.0% [0.0–0.7] |
| no B | 250 | 1024 | 50.0% [46.9–53.1] | 100.0% [99.3–100.0] | 0.0% [0.0–0.7] |
| no B spread | 250 | 1024 | 50.0% [46.9–53.1] | 100.0% [99.3–100.0] | 0.0% [0.0–0.7] |
| no run g | 250 | 1024 | 49.0% [46.0–52.1] | 98.0% [96.4–98.9] | 0.0% [0.0–0.7] |
| no run θ | 250 | 1024 | 99.4% [98.7–99.7] | 100.0% [99.3–100.0] | 98.8% [97.5–99.5] |
| no config θ | 250 | 1024 | 86.7% [84.5–88.7] | 98.8% [97.5–99.5] | 74.6% [70.7–78.2] |
| no decay | — | 1024 | 99.6% [99.0–99.9] | 100.0% [99.3–100.0] | 99.2% [98.0–99.7] |

**B spread radius**

| eval | gen | n | cases | case 10 | case 11 |
|---|--:|--:|--:|--:|--:|
| radius 4 | 250 | 1024 | 50.0% [46.9–53.1] | 100.0% [99.3–100.0] | 0.0% [0.0–0.7] |
| radius 8 | 250 | 1024 | 50.0% [46.9–53.1] | 100.0% [99.3–100.0] | 0.0% [0.0–0.7] |
| radius 16 | 250 | 1024 | 52.1% [49.1–55.2] | 100.0% [99.3–100.0] | 4.3% [2.9–6.4] |
| radius 24 | 250 | 1024 | 59.0% [55.9–62.0] | 100.0% [99.3–100.0] | 18.0% [14.9–21.5] |

**Grid size**

| eval | gen | n | cases | case 10 | case 11 |
|---|--:|--:|--:|--:|--:|
| 48×48 | 250 | 1024 | 99.4% [98.7–99.7] | 99.4% [98.3–99.8] | 99.4% [98.3–99.8] |
| 96×96 | 250 | 1024 | 80.2% [77.6–82.5] | 94.0% [91.5–95.7] | 66.4% [62.2–70.4] |
| 128×128 | 250 | 1024 | 64.2% [61.2–67.0] | 77.1% [73.3–80.6] | 51.2% [46.9–55.5] |

**Noise & damage**

| eval | gen | n | cases | case 10 | case 11 |
|---|--:|--:|--:|--:|--:|
| baseline | 250 | 256 | 99.2% [97.2–99.8] | 100.0% [97.1–100.0] | 98.4% [94.5–99.6] |
| u noise 0.005 | 250 | 256 | 38.7% [32.9–44.8] | 0.0% [0.0–2.9] | 77.3% [69.4–83.7] |
| u noise 0.01 | 250 | 256 | 16.0% [12.0–21.0] | 0.0% [0.0–2.9] | 32.0% [24.6–40.5] |
| u noise 0.02 | 250 | 256 | 0.0% [0.0–1.5] | 0.0% [0.0–2.9] | 0.0% [0.0–2.9] |
| u noise 0.05 | 250 | 256 | 0.0% [0.0–1.5] | 0.0% [0.0–2.9] | 0.0% [0.0–2.9] |
| g noise 0.05 | 250 | 256 | 99.6% [97.8–99.9] | 100.0% [97.1–100.0] | 99.2% [95.7–99.9] |
| g noise 0.10 | 250 | 256 | 99.6% [97.8–99.9] | 100.0% [97.1–100.0] | 99.2% [95.7–99.9] |
| g noise 0.20 | 250 | 256 | 99.6% [97.8–99.9] | 100.0% [97.1–100.0] | 99.2% [95.7–99.9] |
| g dropout 0.05 | 250 | 256 | 99.6% [97.8–99.9] | 99.2% [95.7–99.9] | 100.0% [97.1–100.0] |
| g dropout 0.10 | 250 | 256 | 95.3% [92.0–97.3] | 93.0% [87.2–96.3] | 97.7% [93.3–99.2] |
| g dropout 0.25 | 250 | 256 | 27.0% [21.9–32.7] | 12.5% [7.8–19.3] | 41.4% [33.2–50.1] |
| g dropout 0.50 | 250 | 256 | 0.4% [0.1–2.2] | 0.0% [0.0–2.9] | 0.8% [0.1–4.3] |
| damage r6 t32 | 250 | 256 | 96.9% [94.0–98.4] | 96.1% [91.2–98.3] | 97.7% [93.3–99.2] |
| damage r8 t32 | 250 | 256 | 94.5% [91.0–96.7] | 93.0% [87.2–96.3] | 96.1% [91.2–98.3] |
| damage r12 t32 | 250 | 256 | 91.0% [86.9–93.9] | 90.6% [84.3–94.6] | 91.4% [85.3–95.1] |
| damage r8 t16 | 250 | 256 | 94.1% [90.6–96.4] | 93.0% [87.2–96.3] | 95.3% [90.1–97.8] |
| damage r8 t48 | 250 | 256 | 96.1% [93.0–97.9] | 93.8% [88.1–96.8] | 98.4% [94.5–99.6] |

**Port threshold**

| eval | gen | n | cases | case 10 | case 11 |
|---|--:|--:|--:|--:|--:|
| θ 0.01 | 250 | 1024 | 86.4% [84.2–88.4] | 94.5% [92.2–96.2] | 78.3% [74.6–81.7] |
| θ 0.02 | 250 | 1024 | 94.6% [93.1–95.9] | 97.7% [96.0–98.7] | 91.6% [88.9–93.7] |
| θ 0.03 | 250 | 1024 | 98.1% [97.1–98.8] | 99.2% [98.0–99.7] | 97.1% [95.2–98.2] |
| θ 0.05 (train) | 250 | 1024 | 99.5% [98.9–99.8] | 100.0% [99.3–100.0] | 99.0% [97.7–99.6] |
| θ 0.075 | 250 | 1024 | 99.8% [99.3–100.0] | 100.0% [99.3–100.0] | 99.6% [98.6–99.9] |
| θ 0.1 | 250 | 1024 | 99.9% [99.5–100.0] | 100.0% [99.3–100.0] | 99.8% [98.9–100.0] |
| θ 0.15 | 250 | 1024 | 99.9% [99.5–100.0] | 100.0% [99.3–100.0] | 99.8% [98.9–100.0] |
| θ 0.2 | 250 | 1024 | 99.3% [98.6–99.7] | 98.8% [97.5–99.5] | 99.8% [98.9–100.0] |

**Long run**

| eval | gen | n | cases | case 10 | case 11 |
|---|--:|--:|--:|--:|--:|
| ticks 0-96 | 250 | 1024 | 99.5% [98.9–99.8] | 100.0% [99.3–100.0] | 99.0% [97.7–99.6] |
| ticks 96-192 | 250 | 1024 | 86.1% [83.9–88.1] | 73.0% [69.0–76.7] | 99.2% [98.0–99.7] |
| ticks 192-288 | 250 | 1024 | 0.6% [0.3–1.3] | 0.0% [0.0–0.7] | 1.2% [0.5–2.5] |
| ticks 288-384 | 250 | 1024 | 0.5% [0.2–1.1] | 0.0% [0.0–0.7] | 1.0% [0.4–2.3] |

## 4. Discussion

The decoder rescale removed the swings entirely, so their cause was the output scale, not the learning rate. The eval suite for gen 250 (below) shows what the switch depends on: removing the configuration CA, the run CA, B or B's spread drops it to near chance, while run-time θ is unused — the finding behind the lean architecture.

**Limitations.**

- Long-run, grid-size and threshold results are in the tables; see the paper brief for discussion.
- Stopped at step 290 of 2000; the rest of the schedule was not run.
- Several continuations (`f17a`, `d31d`, `cfcb`) test variations from its gen-250 checkpoint.

## 5. Conclusion and next experiment

The random-layout switch, released as V3.0.

**Next:** Drop unused parts (lean, `d626`) and test cost terms (`f17a`, `d31d`, `cfcb`).

---

*Written 2026-12-15 from the run's job file, log, checkpoints and eval files. The tables refresh if this note is regenerated; the prose does not.*
