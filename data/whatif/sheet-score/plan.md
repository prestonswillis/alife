# Plan — sheet-score (2026-12-18, before the runs)

**Goal (user):** keep running experiments until a fitness function is found that is simple, uses no addresses, and
isn't an overly complicated loss.

**Confound found first.** `cd34` trained on 40–64 ticks, scored at the last tick only, evaluated at 56. `3457` and
`f441` changed both the score *and* that protocol (64–128 ticks, scored every 8th tick of the second half). So their
failure may be the long rollouts, not the score.

**Fixed for every arm unless said:** continue `cd34` step 1,325; no damage; cap 1,024; 300 steps (`f441` had already
fallen from 0.919 to 0.605 by step 100, so 300 steps separates a score that holds the fold from one that loses it);
cd34's protocol: ticks 40–64, scored at the last tick only, eval at 56 ticks.

**Round 1.**
| arm | score |
|---|---|
| r1-full | the current surface score: distance + orientation + coverage + area |
| r1-chamfer | distance + coverage only (orient_w 0, area_w 0) |

**Primary measure:** training held-out folded rate and score across the 300 steps (held at ≥ cd34's start = keeps
the fold). Winner gets a full eval (256 starts, seed 777) at its training tick count and at 96.
Later rounds are chosen from these results and appended here as amendments before they run.
