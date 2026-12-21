# What simple score, with no addresses, keeps the growing sheet folded?

**Verdict:** found — the plain two-way surface distance (no addresses, no penalties), trained through only the ticks
after growth at a small learning rate (1e-5). It holds 100% folded for all 300 steps and beats `cd34` (address
score) on every test: twice as long 100% vs 82.4% folded (p = 2e-12), rough start 93.0% vs 85.9% (p = 0.01). It does
not yet heal: torn corners 10.2% vs 5.9% (p = 0.07).

| | |
|---|---|
| run | `0663` |
| name | surface score, lr 1e-5 |
| experiment | `sheet-score` · r9-lr1e-5 (the answer) |
| compared with | `cd34` (start, address score); `7c03` (same, lr 5e-5); 15 earlier arms |
| status | done, 300 steps; evaluated at step 100 (`best_path`) |

## 1. Question and goal
The user asked for experiments to continue until a fitness function is found that is simple, uses no addresses
and isn't an overly complicated loss. Success: continuing `cd34` with it keeps (or improves) the fold under
training, where `3457` and `f441` lost it.

## 2. The score
Each tick it is scored, the sheet is centred and turned so its longest direction is the tube's axis (the cells
never see this). Then:
- 2,048 points spread over the sheet's triangles by area: each one's squared distance to the tube;
- 2,048 points on the tube: each one's squared distance to its nearest sheet point.

The score is the sum of the two means. That's all: no weights, no penalties, no addresses. This is `mesh_grow`'s
surface score (the one that fit the scan in `4a8c`), on the open tube. Both point counts are fixed, so the score
doesn't change with how many triangles carry the same surface (tested).

## 3. What it took (in order; each step is an amendment in `data/whatif/sheet-score/plan.md`)
| round | runs | change | result |
|---|---|---|---|
| 1 | `30d0`, `3a27` | cd34's own short runs, last tick scored | still lost by step 25 |
| — | check | | coverage to sample points paid for extra triangles (0.107 → 0.075 for the same surface split finer) |
| 2 | `0379`, `d2d4` | coverage margin | still lost |
| — | check | | one Adam step at lr 0.002 wrecks cd34 under any score, the address score too (0.035 → 1.92) |
| 3 | `ce4d`, `6356` | lr 5e-5 / 2e-4 | held 25 steps, then slid |
| 4 | `4e77`, `0721` | mesh_grow's surface score | same slide; scratch 0.47 at step 450 (stopped) |
| — | `be30` | control: address score, current code | recovers, 100% folded: the code is fine |
| 5 | `c4e8`, `d30f` | + mesh_grow's crumple penalties | lost; sheets grew to 2.3× the tube's area |
| 6 | `1dc1`, `5d43` | cap 800 / area penalty ×100 | lost |
| — | checks | | the gradient is right (descends at every step size); not the optimizer; not splitting; training only ticks after growth holds |
| 7 | `7c6d`, `0046` | gradient through the last 16 ticks, 40–64-tick runs | lost (the window reached into growth) |
| 8 | `7c03` | 56-tick runs, last 16 ticks (40–56), lr 5e-5 | better than cd34 at step 25, then drifted |
| 9 | **`0663`**, `fbee` | lr 1e-5 / batch 32 | **lr 1e-5 stable for 300 steps**; batch 32 still drifted (stopped) |

So two training rules matter as much as the score: the gradient must not go back through growth, and the step must
be small. The address score tolerated both; an address-free one doesn't.

## 4. Results
256 starts, seed 777, 56 ticks (twice as long = 112; torn corner = torn at tick 28). Both scored by the same
measure (error = area-weighted RMS distance of the triangles from the tube, in radii; folded = error < 0.1 and ≥ 95%
of the tube covered). p: two-proportion z-test on folded, uncorrected.

| condition | `0663` folded | error | covered | triangles | `cd34` folded | error | covered | triangles | p |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| held-out | 100.0% | 0.034 | 100.0% | 797 | 100.0% | 0.053 | 100.0% | 749 | 1 |
| rough start | 93.0% | 0.057 | 99.2% | 767 | 85.9% | 0.074 | 98.8% | 723 | 0.0096 |
| long run | 100.0% | 0.058 | 100.0% | 800 | 82.4% | 0.092 | 99.5% | 750 | 2.2e-12 |
| torn corner | 10.2% | 0.190 | 78.1% | 679 | 5.9% | 0.193 | 77.3% | 642 | 0.073 |

Training held-out (64 starts): step 0 0.947 (100% folded); step 50 0.960 (100%); step 100 0.966 (100%); step 150 0.965
(100%); step 200 0.962 (100%); step 250 0.959 (100%); step 300 0.958 (100%). After step 100 the error creeps up
slowly (0.034 → 0.042).

## 5. Discussion
- The surface score improves what the address score built: lower error, much better long runs (the sheet stays put
  instead of drifting, 100% vs 82.4%), better from rough starts.
- **Limitations.** One seed. It fine-tunes `cd34`; it never trained growth itself (the gradient skips ticks 1–40),
  and from scratch with full backprop it failed (`0721`, `d30f`). The slow rise after step 100 suggests a weaker
  version of the drift remains. Earlier conditions were measured at 96 ticks (`3457`, `f441`); these are at 56.
- Healing isn't solved: 10.2% of torn sheets refold vs 5.9% (p = 0.07). The tear happens at tick 28, during
  growth, which this training never sees.

## 6. Next experiment
Healing with this score: the same settings (lr 1e-5, gradient through only the ticks after the damage), corners torn
after growth (e.g. at tick 40) in half the sheets, runs long enough to regrow (e.g. 80 ticks, gradient through
ticks 40–80).
