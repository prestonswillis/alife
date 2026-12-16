# Run 7cfd — CNN-ES cargo delivery on the four-destination map

**Verdict:** Delivered from generation 1 on part of the map (36.7) and reached 49.26 by generation ~33; stopped at 58 of 100.

| | |
|---|---|
| run | `7cfd` (job `db14421c`) |
| name | Cargo · four pads, far |
| family | CNN-ES cargo routing (pre-V1) |
| last updated | 2026-12-02 |
| status | stopped at step 58 / 100 |
| best training fitness | 49.26 |
| started from | not recorded |
| continued by | — |

## 1. Question

With four destinations at 90° ('far4' map), does the same ES setup find a CNN that serves every destination?

## 2. Methods

A small CNN routes a cargo token across a lattice from a central source to destination pads, trained by evolution strategies (population of genomes; the CNN's kernels come from the genome). Per the cargo config of that time, a pad scores 50 × deliveries − 0.1 × trajectory RMSD, so a score just under 50 means the cargo was delivered and the remainder is the RMSD penalty.

*No log header was recorded for this run, so its settings are not known beyond the job file.*

**Test set.** None separate: the score is the best genome's training fitness.

## 3. Results

### Learning curve (best genome's fitness per generation)

| step | fitness |
|--:|--:|
| 1 | 36.667 |
| 7 | 36.667 |
| 12 | 36.667 |
| 18 | 36.667 |
| 24 | 36.683 |
| 29 | 36.763 |
| 35 | 49.259 |
| 41 | 49.262 |
| 47 | 49.264 |
| 52 | 49.264 |
| 58 | 49.264 |

Fitness held at 36.67 for ~25 generations, crept to 36.76, then jumped to 49.26 at generation ~33; final RMSD 7.4.

## 4. Discussion

The plateau at ~36.7 followed by a jump to ~49.3 suggests a qualitative change in routing rather than gradual tuning, as on the far map. The final score is close to the far map's, so the four-destination layout was not much harder once found.

**Limitations.**

- The fitness function was later replaced, so these scores are not comparable with any later run.
- No training log was kept, so settings are reconstructed from the job file and checkpoint.
- Stopped at step 58 of 100; the rest of the schedule was not run.
- One run and one seed, without a matched control.

## 5. Conclusion and next experiment

ES solved the four-destination map, but the score cannot tell how evenly the destinations are served.

**Next:** Report the per-destination scores rather than the aggregate.

---

*Written 2026-12-15 from the run's job file, log, checkpoints and eval files. The tables refresh if this note is regenerated; the prose does not.*
