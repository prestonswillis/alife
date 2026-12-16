# Run 3afb — learned-CA XOR — direct logits get past OR

**Verdict:** The first run to beat OR: 81% at step 160, with the both-on case partly right.

| | |
|---|---|
| run | `3afb` (job `423c3195`) |
| name | XOR · first past OR |
| family | V1 — learned CA with excitable-media interfaces |
| last updated | 2026-12-04 |
| status | stopped at step 160 / 6250 |
| best training accuracy | 0.8125 |
| started from | fresh wave, direct logits, score 62-63 |
| continued by | — |

## 1. Question

Does reading the output's logits directly let the CA learn the 11 case?

## 2. Methods

As `65cd`, but the output is read as logits directly rather than through the CA's state.

**Test set.** 32 balanced episodes (seed 20261203). Reference points: silent = 0.500, OR = 0.750, XOR = 1.000.

## 3. Results

### Learning curve (training held-out accuracy)

| step | accuracy |
|--:|--:|
| 1 | 0.500 |
| 20 | 0.469 |
| 30 | 0.344 |
| 50 | 0.312 |
| 60 | 0.719 |
| 80 | 0.656 |
| 100 | 0.719 |
| 110 | 0.750 |
| 130 | 0.781 |
| 140 | 0.781 |
| 160 | 0.812 |

First step at or above a level: 0.5 → step 1 · 0.75 → step 110 · 0.9 → never · 0.95 → never · 0.99 → never · 1 → never.

Dipped to 0.34 early, then climbed to 0.812 by step 160, when it was stopped; case 11 at 0.38–0.62.

## 4. Discussion

With the direct readout the 11 case started to move, which no earlier setup had managed.

**Limitations.**

- Stopped at step 160 of 6250; the rest of the schedule was not run.
- One run and one seed, without a matched control.

## 5. Conclusion and next experiment

The readout was the bottleneck.

**Next:** Score full-grid logits (`8706`, which solved XOR by step 90).

---

*Written 2026-12-15 from the run's job file, log, checkpoints and eval files. The tables refresh if this note is regenerated; the prose does not.*
