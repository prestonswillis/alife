# Run 4dbf — wave switch — exact gradients from 05ad, stuck at 0.75

**Verdict:** Did not solve the switch: 0.75 for most of the 300 steps (case 10 wrong — P never fired for A alone).

| | |
|---|---|
| run | `4dbf` (job `5767a85a`) |
| name | Switch · exact gradients |
| family | V2 — wave transistor / switch, fixed layout |
| last updated | 2026-12-05 |
| status | done at step 300 / 300 |
| best training accuracy | 0.9167 |
| started from | `05ad` — route_05ad_gen60_0.7500_cov0.877.pt |
| continued by | `3003` |
| architecture | `config_plus_run_ca_sink_v13` · 18,126 parameters |
| best checkpoint | `route_4dbf_gen300_0.7500_cov0.692.pt` (12 saved) |

## 1. Question

Do exact gradients, continuing from `05ad` gen 60, get past the case-10 failure?

## 2. Methods

Fixed layout on a 64×64 excitable medium. *Transistor:* P reads A's channel and should fire for A and not B. *Switch* (sink architectures): P = A and not B, S = A and B. In the config + run CA variants a configuration CA lays down wires from P/A/B/S beacons during a 128-tick warm-up and a run CA reshapes A's channel live from B's control wave.

| setting | value |
|---|---|
| layout | `fixed` |
| grid | `64x64` |
| hidden | `16` |
| warmup | `128` |
| route | `96` |
| steps | `300` |
| batch | `16` |
| lr | `0.0003` |
| sharpness | `12` |
| gradients | `exact` |
| loss | `class-balanced BCE + coverage (target 0.15, lambda while arrival >= 0.95 / <= 0.05)` |

**Test set.** The four input cases on the one fixed layout, so 'held-out' here means the same layout.

## 3. Results

### Learning curve (training held-out accuracy)

| step | accuracy |
|--:|--:|
| 1 | 0.500 |
| 30 | 0.750 |
| 60 | 0.750 |
| 90 | 0.500 |
| 120 | 0.500 |
| 150 | 0.750 |
| 180 | 0.750 |
| 210 | 0.750 |
| 240 | 0.750 |
| 270 | 0.750 |
| 300 | 0.750 |

First step at or above a level: 0.5 → step 1 · 0.75 → step 10 · 0.9 → never · 0.95 → never · 0.99 → never · 1 → never.

Held 0.75 (balanced accuracy 0.917) from step ~140 to the end; coverage 0.69, latency ~81.

### Best checkpoint — training held-out set

`route_4dbf_gen300_0.7500_cov0.692.pt`:

| metric | value |
|---|--:|
| cases fully correct | 0.750 |
| balanced accuracy (per output) | 0.917 |
| P correct | 1.000 |
| S correct | 0.750 |
| case 00 | 1.000 |
| case 10 | 0.000 |
| case 01 | 1.000 |
| case 11 | 1.000 |
| layouts with every case right | 0.000 |
| coverage (lit fraction) | 0.692 |
| latency (ticks) | 81.0 |
| weakest firing peak | 0.822 |
| strongest silent peak | 0.874 |
| BCE | 0.404 |

## 4. Discussion

Exact gradients stopped the collapse but did not fix case 10; the model kept one case wrong.

**Limitations.**

- One run and one seed, without a matched control.

## 5. Conclusion and next experiment

Stable but stuck: the problem is the optimisation, not the gradient estimator.

**Next:** Lower learning rate (`3003`).

---

*Written 2026-12-15 from the run's job file, log, checkpoints and eval files. The tables refresh if this note is regenerated; the prose does not.*
