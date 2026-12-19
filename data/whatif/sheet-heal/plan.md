# Plan — sheet-heal (2026-12-18, before the run)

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
