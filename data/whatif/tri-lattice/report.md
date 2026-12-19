# What if the sheet were made of triangles?

**Verdict:** supported on the primary test, contradicted on the secondaries.
- **Primary (met):** on fresh starts the triangular sheet folded **251/256 = 98.0%** against **511/512 = 99.8%**
  for the square one. That is −1.8 points, inside the 5-point margin (non-inferiority p = 0.0001).
- **Secondaries (failed):** it tore **20% more** mid-fold, not less. From rougher starts it fell outside the
  margin (93.4% vs 100%). Run on for twice the ticks, it **lost the cylinder every time (0/256)**, where both
  square seeds held it (512/512).
- **Caveat:** only one of the two triangular seeds could be evaluated.

| | |
|---|---|
| run | `6077` (job `b3fbc383`) |
| name | Triangle sheet 1 |
| experiment | `tri-lattice` · triangular-1 arm (treatment) |
| compared with | `f15c`, `caf5` (square, control); `5870` (triangular, stopped) |
| status | done, 1,500 steps; evaluated |

## 1. Hypothesis

**User's hypothesis:** "we used triangle polygons." Read (with the user) as: the sheet's cells sit on a
triangular lattice (each with 6 neighbours, all at the same distance) instead of the square one (8 neighbours:
4 sides at 1, 4 diagonals at √2), in the sheet-fold experiment (`sheet-fold`, where the square lattice's
tested seed `ca89` gathered 256/256 fresh starts into a closed cylinder).

- **Question.** Does a sheet of triangles gather into a closed cylinder as reliably as a sheet of squares,
  and does it tear less on the way?
- **H₁.** The triangular lattice folds held-out starts at least as reliably as the square one, within 5
  points. Secondary, directional: it stretches its links less mid-fold, because a triangle can't shear the
  way a square can.
- **H₀.** The triangular lattice folds held-out starts at least 5 points less often than the square one.
- **Independent variable.** `lattice`: `square` (control) vs `triangular` (treatment).
- **Dependent variables.**
  - *Primary:* held-out **folded rate**, pooled over each lattice's evaluated seeds. 256 fresh starts per seed
    (seed 777), 56 ticks; folded = shape error < 0.1 radii and seam gap < 1.5 spacings (unchanged).
  - *Secondary:*
    - peak stretch: per start, the worst tick's 99th-percentile link length / rest length, averaged;
      square `ca89` = 3.19;
    - stretch at the end (largest link);
    - folded rate from rough starts (3× noise) and after twice the ticks (long run);
    - first step with training held-out shape score ≥ 0.9;
    - how many seeds the stall rule stops.
- **Prediction.**
  - Supports H₁: the triangular pooled folded rate is ≥ square's − 5 points (one-sided non-inferiority
    z-test, p < 0.05).
  - Refutes H₁: the triangular rate is lower by ≥ 5 points, or no triangular seed finishes training.
  - The stretch prediction is supported if the triangular mean peak stretch is ≥ 20% lower than square's.

## 2. Methods

Code change, default unchanged. New setting `lattice` (default `square`) in `lab/experiments/sheet_fold`.
Checked before any run: the square default replays `ca89`'s 57 frames and its evaluation bit for bit.

| arm | run | lattice | steps | warm start | seed | outcome |
|---|---|---|--:|---|---|---|
| triangular-1 | `6077` | triangular | 1500 | fresh | 0x6077 | ran all 1500; **evaluated** |
| triangular-2 | `5870` | triangular | 1500 | fresh | 0x5870 | stopped at 725 (stalled, best 0.880) |
| square-1 | `f15c` | square | 1500 | fresh | 0xf15c | ran all 1500; **evaluated** |
| square-2 | `caf5` | square | 1500 | fresh | 0xcaf5 | ran all 1500; **evaluated** |

New square seeds, trained now with the same code version as the triangular ones, form the control. The
earlier `sheet-fold` square seeds (`ca89`, `7fbc`, `d96e`, `513a`) are a reference only, not part of the test.

Everything else is fixed, as in `sheet-fold`:
- the sheet: 24 × 16 cells, hidden 16, MLP 128;
- training: batch 8, Adam lr 2e-3, the same schedule, ticks 40–64, noise σ 0.05, fire rate 0.5,
  moves ≤ 0.6 per tick, the pairwise-distance loss.

The two lattices differ in more than the neighbours:
- **Shape.** The triangular sheet is a parallelogram with rows √3/2 apart, so it is 13.9 units long against 15,
  and its seam closes along a slant. It has the same 384 cells and the same cylinder radius.
- **Inputs.** Its cells sense 6 neighbours (136 inputs) against 8 (176).

- **Checkpoint selection.** `best_path` for every arm (best training held-out shape score).
- **Evaluation.** `eval_heldout.py`, 256 starts, seed 777, three conditions, now also measuring stretch.
- **Statistics.**
  - Folded rate: Wilson 95% intervals, and a one-sided non-inferiority z-test (margin 5 points, α 0.05).
  - Stretch: Welch t-test on the per-start peak stretch.
  - Uncorrected.
- **Stall rule.** The experiment's own (solved mark 0.9, as amended in `sheet-fold`). A stopped arm isn't
  evaluated; if a lattice has no finished seed, the primary is reported as untestable for it.
- **Budget.** 4 arms in parallel, about 15–25 min, plus about 1 min of evals.
- **Known confounds.** Two seeds per lattice; in `sheet-fold`, 1 of 4 square seeds didn't learn before the
  stall rule stopped it. Shape and input-size differences, as above.
- **Pilot (before this plan, scratch only).** One triangular run of 400 steps: shape score 0.885 at step 400,
  0.2 s/step (square 0.3).

**Stall rule, and what it stopped.** The experiment's own solved mark, 0.9. It stopped `5870` (triangular-2)
at step 725: best 0.880 over the last 300 steps vs 0.868 before. Not evaluated.

**Deviations from plan.md.**
- The triangular pool is one seed (`6077`, 256 starts) instead of two.
- Triangular-1's first launch drew a run id an old run already used and was refused before it started. It was
  relaunched unchanged as `6077`.

## 3. Results

**Primary: folded rate on fresh starts (seed 777), triangular `6077` vs the pooled square seeds `f15c` + `caf5`.**

| condition | triangular | square (pooled) | Δ pts | non-inferiority p (margin 5) | two-sided p |
|---|--:|--:|--:|--:|--:|
| held-out | 251/256 = 98.0% [95.5–99.2] | 511/512 = 99.8% [98.9–100.0] | -1.8 | 0.00013 | 0.0091 |
| rough start | 239/256 = 93.4% [89.6–95.8] | 512/512 = 100.0% [99.3–100.0] | -6.6 | 0.85 | 3.7e-09 |
| long run | 0/256 = 0.0% [0.0–1.5] | 512/512 = 100.0% [99.3–100.0] | -100.0 | 1 | 4.9e-169 |

The preregistered primary is the held-out row. The other two rows are secondaries.

**Secondary: shape, seam and stretch (256 starts each).**

| arm | condition | folded | shape error (radii) | seam gap | peak stretch (worst tick's 99th pct link / rest) | largest link at end |
|---|---|--:|--:|--:|--:|--:|
| triangular `6077` | held-out | 251/256 | 0.058 ± 0.010 | 1.14 | 3.79 ± 0.27 | 1.98 |
| triangular `6077` | rough start | 239/256 | 0.062 ± 0.010 | 1.22 | 3.77 ± 0.26 | 1.98 |
| triangular `6077` | long run | 0/256 | 0.241 ± 0.016 | 2.07 | 3.79 ± 0.27 | 1.57 |
| square `f15c` | held-out | 256/256 | 0.031 ± 0.006 | 0.94 | 3.16 ± 0.20 | 1.23 |
| square `f15c` | rough start | 256/256 | 0.035 ± 0.005 | 0.95 | 3.16 ± 0.20 | 1.28 |
| square `f15c` | long run | 256/256 | 0.035 ± 0.005 | 0.89 | 3.16 ± 0.20 | 1.21 |
| square `caf5` | held-out | 255/256 | 0.025 ± 0.005 | 1.09 | 3.16 ± 0.20 | 1.17 |
| square `caf5` | rough start | 256/256 | 0.030 ± 0.005 | 1.09 | 3.17 ± 0.20 | 1.23 |
| square `caf5` | long run | 256/256 | 0.026 ± 0.005 | 1.11 | 3.16 ± 0.20 | 1.11 |

- **Peak stretch:** triangular 3.79 ± 0.27 vs square 3.16 ± 0.20, a ratio of **1.20** (Welch t = 33). The
  prediction was ≥ 20% *lower*; it came out 20% *higher*.
- **When it tears:** over the ticks (64 starts), the 99th-percentile link peaks at tick 22 for both square seeds
  (2.84 and 2.83 times rest length) and at tick 25 for the triangular one (3.48). The triangular sheet also ends
  looser: its largest link at tick 56 is 1.94 against 1.22 and 1.15.

**Training curves (training held-out set: 64 starts, seed 4242).**

| arm | run | best shape score | its shape error | first score ≥ 0.9 | first folded ≥ 90% | ran to step |
|---|---|---|--:|--:|--:|--:|
| triangular-1 | `6077` | 0.942 (step 1475) | 0.058 | 925 | 1000 | 1500 |
| triangular-2 | `5870` | 0.880 (step 675) | 0.120 | never | never | 725 |
| square-1 | `f15c` | 0.970 (step 1475) | 0.030 | 900 | 975 | 1500 |
| square-2 | `caf5` | 0.975 (step 1475) | 0.025 | 675 | 875 | 1500 |

## 4. Discussion

**Primary.** H₁ holds narrowly. At the trained length the triangular sheet folds nearly as often as the square
one: −1.8 points, 95% intervals [95.5, 99.2] vs [98.9, 100]. Its cylinders are rougher, though: shape error
0.058 against 0.025–0.031, and its seam is a little more open.

**Everything else points the other way.**
- **It doesn't hold the shape.** After 112 ticks (twice the 56 it is judged at; training used 40–64) the
  triangular sheet's shape error has grown to 0.24 radii and none of its starts still count as folded. Both
  square seeds stay at about 0.03 with the seam closed. The square rule seems to have learned to stop once the
  tube is formed; this triangular rule only gets the shape right around the ticks it was trained on.
- **It tears more, not less.** The idea that triangles resist shear assumes something holds the links at their
  length. Nothing here does: the cells are free particles and the loss scores only the final shape (see
  `sheet-fold`). The rigidity of a triangle mesh never comes into play. What does differ is information: each
  triangular cell senses 6 neighbours against 8, and none of them is diagonal.
- **Rougher starts:** 93.4% vs 100%, outside the margin.

**Limitations.**
- One evaluated triangular seed. The other stalled at 0.880, below the folded threshold, after a curve much
  like the slower square seeds'. Training-seed variance is the main uncertainty: the instability might be this
  seed's, not the lattice's.
- The lattices differ in more than their neighbours:
  - the triangular sheet is a parallelogram, 13.9 units long against 15;
  - its seam closes along a slant;
  - its cells have 136 inputs against 176.
- No time penalty in either lattice, so holding the shape after tick 64 was never trained for. It is a
  generalisation test that the square seeds passed and this triangular one didn't.
- Six tests (3 conditions × 2 kinds), uncorrected. The long-run and stretch differences are far beyond any
  correction; the held-out non-inferiority (p = 0.0001) survives one as well.

## 5. Conclusion and next experiment

A triangular lattice can learn to gather into a cylinder about as reliably as a square one at the trained length,
but in this test it tore more on the way, coped worse with rough starts, and couldn't hold the shape afterwards.
Triangles don't help here, because nothing in the model makes the sheet behave like a material: the cells are
free particles, and the lattice only decides who senses whom.

**Next:** the no-stretch version raised in `sheet-fold`. Keep every link at its rest length each tick, so the
cells must bend the sheet rather than fly. That is where a triangle mesh's rigidity would matter, and the
square-vs-triangle question becomes worth asking again.
