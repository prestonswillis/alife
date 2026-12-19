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

## Amendment 1 (after round 1, before round 2)
Round 1: both scores lost the fold within 25 steps even on cd34's short protocol (0.947 → 0.655 distance+coverage,
→ 0.711 full). Diagnosis: the score's gradient points the same way on independent batches (cosine 0.93–0.98, vs
0.22–0.72 for the address score), i.e. a steady bias. Splitting cd34's own sheet finer without moving it lowered the
coverage term 0.107 → 0.081 → 0.075: coverage measures distance to sample points, so it pays for extra triangles.
Fix: `cover_margin` m — a tube point's gap counts only beyond m: max(d − m, 0)². m = 0.75 makes the term resolution
independent on cd34's sheets (0.0000 at every subdivision level).

**Round 2** (same protocol as round 1):
| arm | score |
|---|---|
| r2-chamfer | distance + coverage, margin 0.75 (orient 0, area 0) |
| r2-full | distance + orientation + coverage + area, margin 0.75 |

## Amendment 2 (after round 2, before round 3)
Round 2 (margin 0.75): both arms still lost the fold by step 25 (`0379` 0.947 → 0.693; training loss 0.12 → 1.5).
Diagnosis: one Adam step at lr 0.002 from `cd34`, on a fixed batch, raises **any** score — the address score it was
trained on goes 0.035 → 1.92 after one step, the surface score 0.044 → 0.135 → … → 2.04 after four. Checkpointing
changes nothing (identical numbers with it off). `cd34` finished its own training at lr 0.002 × 0.09 = 1.8e-4, and a
continuation restarts a fresh optimizer at 0.002. On the same check, lr 5e-5 lowers the surface score steadily
(0.044 → 0.035); 2e-4 helps for one step, then drifts up.
So rounds 1–2 (and `3457`, `f441`) tested a learning-rate shock, not the score.

**Round 3** (same protocol; simplest score: distance + coverage, margin 0.75, orient 0, area 0):
| arm | lr |
|---|---|
| r3-lr5e-5 | 5e-5 |
| r3-lr2e-4 | 2e-4 |

## Amendment 3 (after round 3, before round 4)
Round 3: at lr 5e-5 (`ce4d`) the fold held for 25 steps (0.930, 100% folded) then slid to 0.725 by step 100; at
2e-4 (`6356`) it was lost by step 25. So the margin-corrected score still drives the sheet downhill, only slower.
Change of score, to the one `mesh_grow` used to fit the scan (`4a8c`) with no addresses — `score=surface`:
2,048 points spread over the sheet's triangles by area, each one's squared distance to the tube, plus each of 2,048
tube points' squared distance to its nearest sheet point. Two terms, no weights, no margin; the point counts are
fixed, so the score doesn't depend on how many triangles carry the surface (test: a tube at 4× the triangles scores
the same). The measures are unchanged.

**Round 4:**
| arm | start | lr | steps |
|---|---|---|---|
| r4-scratch | from scratch (as `4e93`), protocol as cd34's | 0.002 | 1,500 |
| r4-warm | `cd34` step 1,325 | 5e-5 | 300 |

## Amendment 4 (after round 4 and a control, before round 5)
- `4e77` (surface score from cd34, lr 5e-5): held for 25 steps (0.933), then slid to ~0.70 — the same level as
  rounds 1–3.
- `0721` (surface score from scratch): 0.47 at step 450, noisy; stopped by me to free the CPU, not evaluated.
- **Control `be30`** (cd34 continued with its own address score, lr 0.002, current code): dips to 0.887 at step 25,
  recovers to 0.923 and 100% folded by step 100. The training code is fine; address-free scores don't recover.
- `f441`'s sheets reached the 1,024-triangle cap with area > 1: crumpling. `mesh_grow` hit the same and fixed it
  (`4a8c` Amendment 2) with two penalties: `edge_w` × mean relu(edge − split length)² (0.05) and `fold_w` ×
  relu(log(area / target area))² (0.1).

**Round 5** — the surface score + mesh_grow's two penalties at its weights (edge_w 0.05, fold_w 0.1):
| arm | start | lr | steps |
|---|---|---|---|
| r5-warm | cd34 | 0.002 (as the control) | 300 |
| r5-scratch | scratch | 0.002 | 1,500 |

## Amendment 5 (after round 5, before round 6)
- `c4e8` (surface + mesh_grow penalties, from cd34, lr 0.002): 0.434 at step 25, plateau ~0.66.
- `d30f` (same, from scratch): ~0.5 at step 275; stopped by me, not evaluated.
- What the degraded sheets are (8 starts, tick 56): `c4e8` hits the 1,024 cap, area 2.31× the tube's, 42% of
  triangles facing out, edges p95 2.73. `cd34`: 756 triangles, area 0.97×, 98% facing out. The fold penalty at
  0.1 costs 0.07 there against ~2 for the distance terms.
- Reading: the gradient can't see that stretching toward an uncovered spot triggers splits; the address score pulls
  each cell to one point, so it never over-grows. The address-free scores need over-growth stopped.

**Round 6** (surface + edge_w 0.05, from cd34, lr 0.002, 300 steps):
| arm | stops over-growth by |
|---|---|
| r6-cap800 | cap 800 triangles (cd34 grows to ~756); fold_w 0.1 |
| r6-fold10 | fold_w 10 (area 1.2× costs 0.33); cap 1,024 |

## Amendment 6 (after round 6, before round 7)
- Round 6 failed too: `1dc1` (cap 800) ~0.59; `5d43` (fold_w 10) ~0.70 then 0.49.
- **Diagnosis (direct checks, cd34, 8 starts):**
  - The gradient is right: stepping along it lowers the surface loss at every step size from 1e-4 to 3e-2.
  - Not the optimizer: Adam (lr 5e-5) and plain steps along the gradient (3e-3, 1e-2) all improve the held-out
    loss for ~10 steps, then raise it steadily (Adam 0.142 → 0.110 → 0.302 by step 40).
  - Not splitting: training only ticks 40–56 of already-grown sheets (earlier ticks without gradient) lowers it
    0.142 → 0.086 and holds, with splitting on or off (error 0.054 → 0.038).
  - So the harm comes from the gradient through the growth phase (ticks 1–40).
- Fix: `bptt` k — the gradient goes back through only the last k ticks of each rollout; earlier ticks run without
  one. A training setting, not a change to the score.

**Round 7** — the plain surface score (two terms, no penalties), bptt 16, from cd34, 300 steps:
| arm | lr |
|---|---|
| r7-lr2e-3 | 0.002 (as the control) |
| r7-lr2e-4 | 2e-4 |

## Amendment 7 (after round 7, before round 8)
Round 7 failed: `7c6d` (lr 0.002) 0.564 by step 25; `0046` (lr 2e-4) held 25 steps (0.914) then slid to ~0.60.
Difference from the passing check: there, every rollout ran exactly 56 ticks, so the 16-tick window (40–56) never
reached into growth; here a run can stop at tick 40, putting the window at 24–40, mid-growth.
**Round 8:** `r8-t56` — rollouts of exactly 56 ticks, bptt 16, lr 5e-5 (the check's setup in the real trainer); and
the check itself extended to 120 steps.

## Amendment 8 (after round 8, before round 9)
- `7c03` (56-tick runs, bptt 16, lr 5e-5): step 25 beats cd34 everywhere at 56 ticks (held-out error 0.034 vs
  0.053; rough start 93.0% vs 85.9%; twice as long 100% vs 82.4%; torn corner 10.9% vs 5.9%). It then drifts:
  0.912 at step 75, 0.69 at 225. The 120-step check drifts the same way after ~40 steps.
- Hypothesis: once the shared improvement is used up, batch noise random-walks the network along directions the
  surface score barely sees.
**Round 9** (as `7c03`, 300 steps): `r9-batch32` (batch 32: half the noise); `r9-lr1e-5` (lr 1e-5).
