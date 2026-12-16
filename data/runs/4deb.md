# Run 4deb — learned-CA XOR — stuck at 50% for 4,300 steps

**Verdict:** Stuck at 50% for 4,300 steps, flipping between 'P never fires' and 'P always fires'.

| | |
|---|---|
| run | `4deb` (job `bc22b7ca`) |
| name | XOR · all or nothing |
| family | V1 — learned CA with excitable-media interfaces |
| last updated | 2026-12-03 |
| status | recorded as *running*, but no process is alive: it was stopped without updating its status at step 4300 / 6250 |
| best training accuracy | 0.5 |
| started from | fresh V1.0 CA |
| continued by | — |

## 1. Question

Given thousands of steps, does a larger learned CA find XOR?

## 2. Methods

A 64×64 learned CA (hidden 16, 64-tick unroll) on an excitable medium, with A and B at random positions.

**Test set.** 32 balanced episodes (seed 20261203). Reference points: silent = 0.500, OR = 0.750, XOR = 1.000.

## 3. Results

### Learning curve (training held-out accuracy)

| step | accuracy |
|--:|--:|
| 1 | 0.500 |
| 430 | 0.500 |
| 860 | 0.500 |
| 1290 | 0.500 |
| 1720 | 0.500 |
| 2150 | 0.500 |
| 2580 | 0.500 |
| 3010 | 0.500 |
| 3440 | 0.500 |
| 3870 | 0.500 |
| 4300 | 0.500 |

First step at or above a level: 0.5 → step 1 · 0.75 → step 10 · 0.9 → never · 0.95 → never · 0.99 → never · 1 → never.

Accuracy 0.500 at every check from step 1 to 4,300 of 6,250; the loss stayed at ~2.0.

## 4. Discussion

The output only ever took the two trivial states, each worth 50%. Length of training did not help: the signal for 'fire for one input but not two' never appeared.

**Limitations.**

- Recorded as running, but no process is alive: it was stopped without updating its status.
- Stopped at step 4300 of 6250; the rest of the schedule was not run.
- One run and one seed, without a matched control.

## 5. Conclusion and next experiment

Training longer was not the fix; how the output is read and scored had to change.

**Next:** Score the output port directly and in the final ticks (`65cd`).

---

*Written 2026-12-15 from the run's job file, log, checkpoints and eval files. The tables refresh if this note is regenerated; the prose does not.*
