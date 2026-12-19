# Plan — sheet-plane (2026-12-18, before the run)

**Question.** Did the new surface score break `3457`, or the damage?

**Why.** `3457` changed two things at once from `cd34`: the plane score (no addresses) and tearing a corner off half
the training sheets. It folded 0% everywhere (error 0.236 vs `cd34`'s 0.081). This run keeps the score and drops the
damage.

**The run.** Exactly `3457`'s settings (continue `cd34` step 1,325; plane score, weights 1; 64–128 ticks; every 8th
tick of the second half scored; 1,500 steps; eval at 96 ticks; cap 1,024) except **heal = 0** (no tearing).
Estimated wall-clock: about 60–70 minutes.

**Measures** (256 starts, seed 777), as in sheet-heal: error, coverage, folded (error < 0.1 and coverage ≥ 0.95);
held-out, 3× noisier start, twice as long, torn corner.

**Comparison.** `3457` (with damage) and `cd34` (the start), same measures.

**H₁.** Without damage the plane score keeps the sheet folded: held-out folded ≥ 50%.
**H₀ (the score is the problem).** Held-out folded stays near `3457`'s 0%.
Reading: if H₁, the damage broke `3457`; if H₀, the score did. One seed.
