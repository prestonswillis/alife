# Run f3da — waveguide OR router — squeezing the wire kills the signal

**Verdict:** Held 100% only while lighting the whole grid; when the pressure to light less took hold, accuracy fell to 34% at 4% coverage.

| | |
|---|---|
| run | `f3da` (job `6d363b75`) |
| name | OR router · squeezed too hard |
| family | Waveguide router |
| last updated | 2026-12-04 |
| status | stopped at step 930 / 2000 |
| best training accuracy | 0.4375 |
| started from | fresh waveguide OR router (1-ch, spread_w=0.6) |
| continued by | — |
| best checkpoint | `route_f3da_gen590_1.0000_cov0.725.pt` (36 saved) |

## 1. Question

Can a coverage penalty narrow a flooded grid down to a wire without losing the signal?

## 2. Methods

On a 64×64 grid a CA lays down a waveguide during a warm-up so that a wave from A or B reaches P (OR routing). A coverage term pushes the lit fraction of the grid down, applied only while arrivals stay ≥ 0.95 when P should fire and ≤ 0.05 when it should not (a Lagrange-style λ).

| setting | value |
|---|---|
| grid | `64x64` |
| hidden | `16` |
| warmup | `32` |
| route | `64` |
| steps | `2000` |
| batch | `16` |
| lr | `0.001` |
| spread_w | `0.6` |

**Test set.** 32 balanced episodes covering all four input cases.

## 3. Results

### Learning curve (training held-out accuracy)

| step | accuracy |
|--:|--:|
| 1 | 1.000 |
| 90 | 1.000 |
| 190 | 1.000 |
| 280 | 1.000 |
| 370 | 1.000 |
| 460 | 1.000 |
| 560 | 1.000 |
| 650 | 0.375 |
| 740 | 0.500 |
| 840 | 0.562 |
| 930 | 0.438 |

Accuracy 1.0 with coverage 1.0 to step ~550, then a crash to 0.34 with coverage 0.04 at step 660, recovering only to 0.53 by step 880.

### Best checkpoint — training held-out set

`route_f3da_gen590_1.0000_cov0.725.pt`:

| metric | value |
|---|--:|
| cases fully correct | 1.000 |
| case 00 | 1.000 |
| case 10 | 1.000 |
| case 01 | 1.000 |
| case 11 | 1.000 |
| coverage (lit fraction) | 0.725 |
| latency (ticks) | 28.6 |
| BCE | 0.019 |

## 4. Discussion

The penalty pushed coverage down faster than the CA could form paths, so the routes broke instead of narrowing.

**Limitations.**

- Stopped at step 930 of 2000; the rest of the schedule was not run.
- One run and one seed, without a matched control.

## 5. Conclusion and next experiment

Coverage has to come down only while the answers stay right.

**Next:** Gate the coverage pressure on correct arrivals (the λ in `4873`), which reached 30% and then 14% coverage.

---

*Written 2026-12-15 from the run's job file, log, checkpoints and eval files. The tables refresh if this note is regenerated; the prose does not.*
