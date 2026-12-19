# Plan — sheet-grow (preregistered 2026-12-18, before the run)

## 1. Hypothesis

- **Question.** Can the folding sheet grow from a small patch the way the 3-D mesh grows from a prism, splitting its
  stretched edges, and roll itself into the tube?
- **Background.**
  - The sheet-fold runs start from a full 24 × 16 sheet.
  - The 3-D growing mesh (`5c30`) reaches a held-out fit of 0.115 radii on the capped cylinder.
- **The setup (`grow=1`, new).**
  - The sheet starts as a 3 × 3 triangle patch (9 cells, 8 triangles, spacing 1) in the x–z plane.
  - Each tick every cell moves (up to 0.6). Then every edge longer than 2.0 splits, border edges too, up to 512
    triangles.
  - A cell senses its neighbours' mean offset and hidden state, its number of neighbours, whether it is on the
    border, and the sheet's normal.
- **Target.** The open tube of the 24 × 16 sheet's cylinder: radius 24 / 2π, length 15, no caps.
- **Loss.** Each cell's squared distance to the tube, plus each of 2,048 tube points' squared distance to its
  nearest cell, with the sheet centred. It is the 3-D run's cells-only score with the caps removed.
- **"Rolled."** Fit error < 0.1 radii and at least 95% of the tube within 1 spacing of a cell. The second condition
  means the seam is closed.
- **H₁.** A held-out mean fit below 0.1 radii and at least 50% of starts rolled.
- **H₀.** Otherwise.
- **Dependent variables.**
  - *Primary:* held-out mean fit and rolled share (`eval_heldout.py`, 256 starts, seed 777).
  - *Secondary:* coverage, rough start, long run, triangles, longest edge, training curve.

## 2. Design

| arm | run | grow | steps | seed |
|---|---|---|--:|---|
| growing sheet | (run id) | 1 (3 × 3 patch, split 2.0, ≤ 512 triangles) | 1500 | run id |

- **Everything else as in sheet-fold and `5c30`:** hidden 16, MLP 128, batch 8, lr 2e-3, ticks 40–64, noise 0.05,
  cells update at random (half per tick).
- **No control arm.** The question is whether it can; it is set against `5c30` informally.
- **Other settings.** `--no-stall-stop`; checkpoint `best_path`.
- **Budget.** About 0.5 s per step, so about 15 min.
- **Checked before launch.** 30 steps: it grows to 512 triangles and the fit falls from 1.06 to 0.42.

## Amendment 1 — the fixed sheet's own code, growing (2026-12-18, before the rerun)

The first run, `29fe`, used a new open triangle mesh with its own sensing and loss. That was not what the user asked
for ("copy the cylinder sheet code and make it grow"). It was stopped at step 525: it grew into a crumpled lump.
This rerun replaces that design (`grow=2`, `sheet_fold.growsheet`).

- **Code.** The fixed sheet's own code, unchanged: FoldNCA with its 8 neighbour slots, square lattice, no held
  edges, and `pair_loss` against the 24 × 16 cylinder.
- **Growth.**
  - The sheet starts as 3 × 3 cells: columns at addresses 0, 12, 23 and rows at 0, 8, 15, laid flat with spacing
    1.
  - After each tick, a column (row) is inserted halfway between the addresses of two neighbouring columns (rows)
    wherever those addresses are 2 or more apart and the links between them are longer than 2.0 on average.
  - The new cells' positions and hidden states are interpolated.
  - Once every address is filled it is the 24 × 16 sheet.
- **Score.** `pair_loss` against the cylinder's cells at the sheet's addresses.
- **"Folded."** As the fixed sheet: grown to full size, error < 0.1 radii, seam < 1.5.
- **Comparison.** The fixed sheet's run `ca89` (same settings, no growth): held-out 100% folded, error 0.026.
- **H₁ (replaces the one above).** At least 50% of held-out starts folded.
- **H₀.** Fewer.
- **Checked before launch.** 40 steps: it grows (up to 80% of the cells), and the loss falls from 11 to 3.7.

## Amendment 2 — the triangle lattice (2026-12-18, before the run)

**Why.** `2b97` (square) rolled into a closed tube (held-out error 0.065, seam 0.97) but grew only 62% of the cells:
a gap two addresses wide wants a link of about 2.0, which never passes the 2.0 split length.

**The rule, as in the 3-D growing mesh.** There an edge splits at 2.0, about 1.4× the length its edges end at
(about 1.45 for 512 triangles over the cylinder). The sheet's links end at 1, so the same proportion gives a
split length of 1.4.
- A gap two addresses wide (target about 2.0) is stretched past it.
- A filled gap (target 1) is not.

**The run.** The triangle lattice, as in the sheet-fold triangle runs (FoldNCA with 6 neighbours, no held edges),
growing from 3 × 3 to 24 × 16 with a split length of 1.4. Everything else as `2b97`.
- Comparison: the triangle sheet run `5870` (fixed sheet) reached a best training score of 0.88, an error of about
  0.12; it was stopped as stalled.
- H₁ unchanged: at least 50% of held-out starts folded (grown to full size, error < 0.1, seam < 1.5).
- Checked: with a split length of 1.4 the sheet grows to exactly 24 × 16.

## Amendment 3 — the triangle sheet growing by the 3-D mesh's rules (2026-12-18, before the run)

`a574` (Amendment 2) was stopped at the user's request: it inserted whole rows and columns, not the 3-D mesh's growth.
The new arm (grow=3, `sheet_fold/meshsheet.py`) puts two existing pieces together:
- **From the 3-D growing mesh (`mesh_grow`):** its cells' sensing, unchanged: own hidden state; the mean of
  neighbours' offsets and hidden states; neighbour count; surface normal. No border flag: a border cell just has
  fewer neighbours. Also its move rule, and its growth by edge splitting (split 2.0, longest first, at most one per
  triangle a tick, up to 512 triangles). The one change: a border edge splits its single triangle.
- **From the triangle sheet:** the 3 × 3 flat start patch (spacing 1) and the pair score against the rolled
  cylinder. Each cell carries its place on the full 24 × 16 sheet, which it never sees; a new cell gets its edge's
  midpoint place.
- Success as the fixed sheet: error < 0.1 radii and seam < 1.5. H₁: at least 50% of held-out starts folded.

## Amendment 4 — keep training `4e93` with a higher triangle cap (2026-12-18, before the run)

At the user's request: continue from `4e93`'s best checkpoint (step 1,425) for 1,500 more steps, with the cap raised
from 512 to 1,024 triangles. Placed on its target, the sheet stops splitting by itself at 568 triangles (no edge over
2.0), so 512 was cutting growth short and 1,024 doesn't bind. Everything else as `4e93`; same success rule and H₁.

## Amendment 5 — cells sense which way their hidden channels rise (2026-12-18, before the run)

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
