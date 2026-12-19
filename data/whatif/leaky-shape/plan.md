# Plan — leaky-shape (preregistered 2026-12-18, before the run)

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

## 2. Design

| arm | run | leaky shape | steps | seed |
|---|---|---|--:|---|
| control | `5c30` (done) | off | 1500 | 0x5c30 |
| treatment | (run id) | leak 0.1, gain 4, 10 sweeps | 1500 | run id |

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
