# Run 1fcc — packet XOR — the medium stays an OR gate

**Verdict:** Stayed an OR gate for all 200 steps: 00, 10 and 01 right, and 11 always fired.

| | |
|---|---|
| run | `1fcc` (job `672f1bfd`) |
| name | XOR · stuck as OR |
| family | V1 — learned CA with excitable-media interfaces |
| last updated | 2026-12-02 |
| status | done at step 200 / 200 |
| best training accuracy | 0.75 |
| started from | fresh xor |
| continued by | — |

## 1. Question

Can a learned CA on an excitable medium make two packets cancel, so that A and B together give no output?

## 2. Methods

Packets on a fixed excitable medium, with a learned CA between inputs A, B and output C (world 24, 22-tick horizon).

**Test set.** 32 balanced pairs (seed 20241202). Silent = 0.500, OR = 0.750, XOR = 1.000.

## 3. Results

### Learning curve (training held-out accuracy)

| step | accuracy |
|--:|--:|
| 1 | 0.750 |
| 21 | 0.469 |
| 41 | 0.750 |
| 61 | 0.750 |
| 81 | 0.750 |
| 101 | 0.750 |
| 120 | 0.750 |
| 140 | 0.750 |
| 160 | 0.750 |
| 180 | 0.750 |
| 200 | 0.750 |

First step at or above a level: 0.5 → step 1 · 0.75 → step 1 · 0.9 → never · 0.95 → never · 0.99 → never · 1 → never.

0.750 from step 1 to 200, with case 11 wrong throughout.

## 4. Discussion

Waves on an excitable medium add like OR for free: either input lights the output. Cancelling two waves needs the CA to do something active, and this setup never found it.

**Limitations.**

- One run and one seed, without a matched control.

## 5. Conclusion and next experiment

'Both on means off' is the hard part of XOR here.

**Next:** A larger learned CA over the whole grid (`4deb`).

---

*Written 2026-12-15 from the run's job file, log, checkpoints and eval files. The tables refresh if this note is regenerated; the prose does not.*
