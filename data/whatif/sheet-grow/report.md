# Run cd34 — the growing triangle sheet, sensing which way its signals rise

**Verdict:** supported — sensing which way each hidden channel rises lifts held-out folding to 98.0% from `71f2`'s 89.8% (z = 3.89, p = 0.0001), and from a 3× noisier start to 18.4% from 4.7%; neither holds the shape on a run twice as long.

| | |
|---|---|
| run | `cd34` (job `6f6caaa4`) |
| name | Triangle sheet, gradient sensing |
| experiment | `sheet-grow` · gradient (Amendment 5) |
| compared with | `71f2` (no gradient) |
| status | finished 1,500 steps; evaluated at step 1,325 (`best_path`) |

## 1. Hypothesis and methods

From `data/whatif/sheet-grow/plan.md`, Amendment 5:

**Why.** Averaging tells a cell how strong each neighbour signal is but not which way it rises. Cutting the
neighbours' hidden states out of `4e93` at test time raised its error from 0.127 to 1.03, so the signals matter;
direction is what they can't carry.

**The change** (`sense_grad=1`). Each cell also senses the mean over its neighbours of (offset to the neighbour) ×
(the neighbour's channel − its own): one 3-D vector per hidden channel, 48 more inputs.

**Comparison.** The arm continues from `4e93` step 1,425, with the new inputs' weights starting at zero, so it starts
out moving exactly as `4e93`. It then trains for 1,500 steps with the cap at 1,024. That is exactly what `71f2`
(Amendment 4) does without the new inputs.
- Primary: held-out folded (256 starts, seed 777), compared with `71f2` by a two-proportion z-test.
- Secondary: held-out error.
- H₁: the gradient arm folds more often than `71f2` (p < 0.05).
- One seed each.

## 3. Results

256 starts, seed 777; each run's best checkpoint (both at step 1,325). Folded = error < 0.1 radii and seam < 1.5
(95% Wilson intervals). Two-proportion z-tests, uncorrected.

| condition | `71f2` folded | error | seam | `cd34` (gradient) folded | error | seam |
|---|--:|--:|--:|--:|--:|--:|
| held-out | 89.8% [85.5%, 93.0%] | 0.084 | 1.06 | 98.0% [95.5%, 99.2%] | 0.069 | 1.09 |
| rough start | 4.7% [2.7%, 8.0%] | 0.183 | 1.36 | 18.4% [14.1%, 23.6%] | 0.149 | 1.30 |
| long run | 0.0% [0.0%, 1.5%] | 0.102 | 1.95 | 0.0% [0.0%, 1.5%] | 0.089 | 1.83 |

- **Held-out:** gradient sensing folds 98.0% (251 of 256) against 89.8% (230), +8.2 points, z = 3.89, p = 0.0001.
  The error falls from 0.084 to 0.069 radii.
- **3× noisier start:** 18.4% against 4.7%, z = 4.84, p < 0.0001. The error falls from 0.183 to 0.149.
- **Twice as long (112 ticks):** neither folds. Both seams open past 1.5 (1.95 and 1.83), though the error stays
  near the limit (0.102 and 0.089). The rule still isn't stable past the 56 ticks it is scored on.
- **Raising the triangle cap alone** (`71f2` against `4e93`, Amendment 4) took held-out folding from 5.9% to 89.8%.
  Both continued runs grow to about 750 triangles, more than the 568 the sheet needs when placed on its target.
- Training (shape, folded on 32 starts): `71f2` 0: 0.872 (9%), 250: 0.861 (3%), 500: 0.877 (9%), 750: 0.881 (12%), 1000: 0.905 (66%), 1250: 0.906 (66%), 1500: 0.912 (75%); `cd34` 0: 0.872 (9%), 250: 0.867 (3%), 500: 0.851 (0%), 750: 0.904 (62%), 1000: 0.924 (94%), 1250: 0.922 (94%), 1500: 0.931 (100%).

## 4. Discussion

- **H₁ (Amendment 5) is supported:** sensing which way each hidden channel rises helps, on held-out starts and more
  so from rough starts. This is one seed per arm, so seed variance isn't measured.
- **Same starting point:** both runs started from the same weights and moved identically at step 0 (both 0.872), so
  the difference comes from the 1,500 steps of training with or without the new input.
- **Mechanism (not tested directly):** with averages alone a cell knows how strong a signal is around it, not which way
  it rises. The gradient gives it that direction, for example which way its seam partner lies.
- **Limitation:** neither rule holds the shape past the trained length.
