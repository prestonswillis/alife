# Run c97d — growing mesh with a leaky shape memory, size-scaled (treatment)

**Verdict:** stopped — on request at step 1,000 of 1500: it tumbled (the long axis keeps turning 25–60° every 16 ticks) and fit poorly (training fit 0.26–0.59). Not evaluated.

| | |
|---|---|
| run | `c97d` (job `8cd15f01`) |
| name | Leaky shape, scaled |
| experiment | `leaky-shape` · treatment arm (rerun) |
| compared with | `5c30` (control); `147f` (fixed gain, stopped); `414a` (leaky velocity) |
| status | stopped on request at step 1,000 of 1500 |

## 1. Hypothesis

- **Question.** Does a leaky integrator of shape let the growing mesh hold its shape over long runs? Each cell's
  moves are summed, with a leak, into its offset from its neighbours.
- **Background.**
  - The control `5c30` drifts from 0.116 at 64 ticks to 0.207 at 512.
  - The motion-smoothing run `414a` (leaky velocity) drifted much more, to 0.716 at 512: a leaky velocity still
    lets the position build up, so the mesh slid away (its centre moved 10 units) and shortened.
- **The mechanism (`shape_leak` 0.1, `shape_gain` 4).**
  - Each cell keeps an offset d, its wanted position relative to its neighbours' mean.
  - On the ticks it updates: d ← 0.9·d + 0.1·4·move. So d is a leaky average of the cell's moves, scaled to edge
    size (up to 2.4).
  - The mesh then relaxes, 10 sweeps per tick, toward x − mean(neighbours) = d, with each mesh's centre held fixed.
  - So the shape is a function of the offsets alone. A steady rule gives steady offsets, hence a steady shape.
  - The mesh cannot slide: its centre is fixed. A shape that drifts needs a rule that keeps changing.
  - The starting offsets are the prism's own.
  - The rule's 3 movement outputs now feed d instead of moving the cell.
- **H₁.** Held-out mean fit ≤ 0.105 (0.01 better than `5c30`).
- **H₂ (stability).** Fit at 512 ticks ≤ 0.187 (0.02 better than `5c30`'s 0.207).
- **H₀.** Neither.
- **Analysis.** Welch's t-tests against `5c30`'s evaluation, α = 0.05 / 2 each.
- **Secondary.** Shaped share, rough start, long run, the 64-tick stability curve, triangles, longest edge.

## 2. Methods

| arm | run | leaky shape | steps | seed |
|---|---|---|--:|---|
| control | `5c30` (done) | off | 1500 | 0x5c30 |
| treatment | `c97d` (rerun after `147f`; Amendment 1) | leak 0.1, gain 4, 10 sweeps | 1500 | run id |

- **Everything else as in `5c30`.**
- **Checked before launch (not a pilot).** 40 training steps: it grows to 512 triangles and the loss falls from 52
  to about 5.
- **Confounds.**
  - One seed.
  - Early training has large swings (extent up to 48 at step 9).
  - The gain of 4 was chosen so the prism can stretch its edges past the split length.
- `--no-stall-stop`; checkpoint `best_path`.

## Amendment 1 — the offset gain shrinks with mesh size (2026-12-18, before the rerun)

**Why.** The first run, `147f`, was stopped at step 650.
- It held its shape: the fit was nearly flat from 128 to 512 ticks.
- But it settled at a poor fit (0.40) with edges of about 7, because offsets of up to 2.4 are magnified across a
  512-triangle mesh. The prism needs large offsets to grow; the full mesh needs small ones.

**The change.** The gain is now 4 × (8 / triangles)^(1/3): 4 on the prism, 1 at 512 triangles, so offsets reach up
to 2.4 at first and up to 0.6 at full size.
- Offsets in units of edge length were considered and rejected: the shape would then have no set size.
- A 60-step check: it is stable, with the longest edges 2.5–4.5.

Hypotheses, thresholds and evaluation are unchanged; the rerun is the treatment arm.

## 3. Results

Stopped on request, not evaluated.

**Training fit (32 starts)** by step: 0: 1.341, 100: 0.473, 200: 0.403, 300: 0.439, 400: 0.328, 500: 0.361, 600: 0.480, 700: 0.455, 800: 0.331, 900: 0.378, 1000: 0.259. The best was 0.252 at step 925, against the control's 0.114. Many starts ended below the 512-triangle cap.

**Tumbling** (8 starts, step-925 checkpoint). The long axis's angle from upright every 16 ticks: 29°, 18°, 9°, **6° at tick 64**, then 20°, 51°, 18°, 15°, 57°, 28°, 34°, 54°, 36°, 39°, 67°, 46°. It turns 25–60° every 16 ticks after tick 64.

- **The rule turns the mesh upright by tick 64,** the end of the scored window, and keeps turning after it.
- **The leaky shape pins the centre but not the orientation.** Offsets live in fixed x, y, z directions, and the rule
  can rotate the mesh by changing them.
- **So the drift has moved from sliding (`414a`) to tumbling.**

All three runs (`5c30`, `414a`, `c97d`) are scored only at the end of a 40–64-tick run. Nothing in training rewards
staying put after it, which points to the training horizon, not the motion physics, as the cause of the long-run drift.
