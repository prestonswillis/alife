# Run 3457 — the growing sheet, learning to heal a torn-off corner

**Verdict:** not supported — 0% of torn sheets folded again (H₁ needs ≥ 50%), and 0% of untorn ones: the new score made the rule worse at everything. Error 0.236 radii against `cd34`'s 0.081; it grows to the 1,024-triangle cap and leaves about 6% of the tube uncovered. `cd34` itself heals 7.4% of torn sheets.

| | |
|---|---|
| run | `3457` (job `98516f5d`) |
| name | Healing sheet |
| experiment | `sheet-heal` · heal |
| compared with | `cd34` (pair score, no damage) |
| status | finished 1,500 steps; evaluated at step 1,300 (`best_path`) |

## 1. Hypothesis and methods

From `data/whatif/sheet-heal/plan.md`:

**Question.** Can the growing triangle sheet heal a torn-off corner if it is scored on its surface rather than on
where each cell belongs?

**Why the score changes.** `cd34` folds 98% of held-out starts, but its pair score ties every cell to an address on
the full sheet, and new cells only get midpoint addresses. So a torn-off corner can never get cells again, and the
score wouldn't miss it.

**The run.** Continue `cd34` (step 1,325: the 3-D mesh's sensing with gradient sensing, edge splitting, cap 1,024
triangles) with:
- **The plane score, no addresses.** Each triangle is scored on lying on the open tube (its corners' and centre's
  squared distance to it) and facing the right way (1 − its normal · the tube's, the same side out everywhere; the
  side is chosen once per sheet).
  - Coverage: each of 2,048 tube points' squared distance to the nearest point of the sheet (cells, triangle centres,
    edge midpoints).
  - Area: (total area / the tube's − 1)².
  - Weights 1.
  - Each tick the score lines the sheet up with the tube (centred; its longest direction along the axis). The cells
    never see this.
- **NCPU-style training** (from `lab/experiments/ncpu_ca`): stochastic updates (fire 0.5, as before); rollout length
  drawn per step from 64–128 ticks (was 40–64); scored across the run, not just at the end.
  - Deviation, for cost: every 8th tick of the second half, always including the last, not every tick. Every tick
    needs about 10 GB and 7 s a step; every 8th needs 1.7 GB and 2.4 s.
  - Noise as before: start positions jittered by 0.05. The NCPU notes list no noise term.
- **Damage.** In half of the training sheets, at a random tick in the run's second quarter, a corner is torn off:
  every cell within 2–4 hops of a random border cell goes, with its triangles. What's left is the largest connected
  piece.
- 1,500 steps; evaluation at 96 ticks. Estimated wall-clock: about 60–70 minutes.

**Measures** (256 starts, seed 777):
- Error: area-weighted RMS distance of the triangles from the tube, in radii.
- Coverage: share of the tube within 1 spacing of the sheet.
- Folded: error < 0.1 and coverage ≥ 0.95.
- Conditions: held-out; 3× noisier start; twice as long; torn corner (every sheet torn at tick 48, measured at 96).

**Comparison.** `cd34` scored by the same measure, on the same conditions.

**H₁.** At least 50% of torn sheets are folded again at tick 96, above `cd34`'s rate.
**H₀.** No more than `cd34`.
One seed.

## 3. Results

256 starts, seed 777, 96 ticks; both runs measured the same way (surface error, coverage; folded = error < 0.1 and
coverage ≥ 95%). `cd34` measured from its own weights with the plane measure; it was trained with the pair score at
40–64 ticks and no damage.

| condition | `3457` folded | error | covered | triangles | `cd34` folded | error | covered | triangles |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| held-out | 0.0% | 0.236 | 94.1% | 1020 | 99.2% | 0.081 | 99.8% | 750 |
| rough start | 0.0% | 0.242 | 90.9% | 1000 | 57.8% | 0.098 | 97.4% | 725 |
| long run | 0.0% | 0.244 | 90.8% | 1021 | 0.0% | 0.137 | 91.1% | 752 |
| torn corner | 0.0% | 0.247 | 87.4% | 1009 | 7.4% | 0.165 | 83.9% | 682 |

Training (held-out shape = 1 − error, folded, coverage): 0: 0.919 / 100% / 1.00, 250: 0.665 / 0% / 0.62, 500: 0.747 / 0% / 0.90, 750: 0.734 / 0% / 0.85, 1000: 0.744 / 0% / 0.91, 1250: 0.728 / 0% / 0.94, 1500: 0.755 / 0% / 0.93.
On 32 held-out starts: `3457` faces the right way 0.887 (1 = all), total area 1.10× the tube's; `cd34` 0.981 and 0.92×.

- **It got worse straight away and never recovered:** shape score 0.919 at the start (it is `cd34`), 0.657 after
  25 steps, at best 0.765 (step 1,300). No held-out start folded at any check.
- **It over-grows:** about 1,020 triangles, at the 1,024 cap, against `cd34`'s 750. With more surface than the tube
  has room for (area 1.10×), the extra has to buckle off it: error 0.236, orientation 0.887.
- **Healing:** it doesn't heal either (0% of torn sheets folded; 87% of the tube covered at tick 96). `cd34`, which
  never saw damage, refolds 7.4% of torn sheets and covers 84%.

## 4. Discussion

H₁ isn't supported. The run doesn't separate the two parts of the change (the new score and the damage), so it
can't say which one hurt. Likely causes, untested:
- **The coverage term pushes outward without limit on splitting:** uncovered tube pulls cells out, stretched
  edges split, and the area term (weight 1) is too weak to stop the sheet from overshooting to the cap.
- **The score lines the sheet up by its longest direction:** while the sheet is growing or torn, that direction can
  swap between ticks, so the target it is scored against jumps.
- **Damage in half the runs** may itself be too hard a task this early.

## 5. Next

Separate the parts: the same continuation with the plane score and no damage. If that also fails, the score is
the problem (try a stronger area weight, or a cap near the 568 triangles the sheet needs). If it folds, the damage
is.
