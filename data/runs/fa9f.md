# Run fa9f — wave transistor — single CA, solved

**Verdict:** Solved the fixed-layout transistor (P = A and not B) at step 90, with firing peaks ≥ 0.95 and silent peaks ≤ 0.05, but coverage stayed at ~1.0.

| | |
|---|---|
| run | `fa9f` (job `3cfaaa9a`) |
| name | Transistor · single CA |
| family | V2 — wave transistor / switch, fixed layout |
| last updated | 2026-12-04 |
| status | stopped at step 330 / 2000 |
| best training accuracy | 1 |
| started from | fresh single-CA transistor |
| continued by | — |
| architecture | `single_ca_v10` · 8,873 parameters |
| best checkpoint | `route_fa9f_gen300_1.0000_cov0.999.pt` (12 saved) |

## 1. Question

Can a single CA, trained with surrogate gradients, make P fire for A alone and stay silent when B is also on?

## 2. Methods

Fixed layout on a 64×64 excitable medium. *Transistor:* P reads A's channel and should fire for A and not B. *Switch* (sink architectures): P = A and not B, S = A and B. In the config + run CA variants a configuration CA lays down wires from P/A/B/S beacons during a 128-tick warm-up and a run CA reshapes A's channel live from B's control wave.

| setting | value |
|---|---|
| layout | `fixed` |
| grid | `64x64` |
| hidden | `16` |
| route | `96` |
| steps | `2000` |
| batch | `16` |
| lr | `0.0003` |
| sharpness | `12` |
| gradients | `surrogate` |
| loss | `class-balanced BCE` |
| beta | `1` |
| height | `0.3` |

**Test set.** The four input cases on the one fixed layout, so 'held-out' here means the same layout.

## 3. Results

### Learning curve (training held-out accuracy)

| step | accuracy |
|--:|--:|
| 1 | 0.750 |
| 30 | 0.750 |
| 70 | 0.750 |
| 100 | 1.000 |
| 130 | 1.000 |
| 160 | 1.000 |
| 200 | 1.000 |
| 230 | 1.000 |
| 260 | 1.000 |
| 300 | 1.000 |
| 330 | 1.000 |

First step at or above a level: 0.5 → step 1 · 0.75 → step 1 · 0.9 → step 90 · 0.95 → step 90 · 0.99 → step 90 · 1 → step 90.

Accuracy sat at 0.75 (case 11 wrong: P fired despite B) until step 90, then 1.0 to the end.

### Best checkpoint — training held-out set

`route_fa9f_gen300_1.0000_cov0.999.pt`:

| metric | value |
|---|--:|
| cases fully correct | 1.000 |
| balanced accuracy (per output) | 1.000 |
| case 00 | 1.000 |
| case 10 | 1.000 |
| case 01 | 1.000 |
| case 11 | 1.000 |
| layouts with every case right | 1.000 |
| coverage (lit fraction) | 0.999 |
| latency (ticks) | 35.0 |
| weakest firing peak | 0.953 |
| strongest silent peak | 0.050 |
| BCE | 0.022 |

## 4. Discussion

The single CA solves the logic, but coverage ~1.0 means the whole grid is active: B blocks A by flooding rather than through a structured gate.

**Limitations.**

- Fixed layout; surrogate gradients.
- Stopped at step 330 of 2000; the rest of the schedule was not run.
- One run and one seed, without a matched control.

## 5. Conclusion and next experiment

The transistor is learnable with one CA, but not with a compact structure.

**Next:** Separate configuration and run CAs (`4072`).

---

*Written 2026-12-15 from the run's job file, log, checkpoints and eval files. The tables refresh if this note is regenerated; the prose does not.*
