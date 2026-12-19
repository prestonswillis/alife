# Plan — sheet-fold (preregistered 2026-12-17, before any run)

## 1. Hypothesis

**User's hypothesis:** "an NCA could learn to fold into a 3-D shape like a cylinder." Sharpened (with the user)
into: a flat sheet of identical cells, each with a 3-D position, folds itself into a cylinder by running one learned
local rule, and the fold comes from cells sensing their lattice neighbours.

- **Question.** Can a neural CA, given only what each cell senses locally, learn to roll a flat 24 × 16 sheet into a
  closed cylinder (its two long edges meeting) from fresh, noisy starts?
- **H₁.** With neighbour sensing, the learned rule folds most fresh starts into a closed cylinder, and far more
  than the same model without neighbour sensing.
- **H₀.** Neighbour sensing doesn't produce closed cylinders on fresh starts any more often than no sensing.
- **Independent variable.** `sense`: `neighbours` (treatment: own hidden state, plus each of its 8 lattice
  neighbours' 3-D offset, hidden state and presence) vs `self` (control: own hidden state only).
- **Dependent variables.**
  - *Primary:* held-out **folded rate**, the fraction of 256 fresh starts (seed 777, never used in training)
    that, after 56 ticks, have shape error < 0.1 and seam gap < 1.5. Shape error is the RMS distance to the target
    cylinder after the best rotation, mirror and shift (Kabsch), in units of the radius. Seam gap is the mean
    distance between the two long edges' matching cells, in rest spacings (1 = closed).
  - *Secondary:* mean shape error; mean seam gap; folded rate from a 3× noisier start ("rough start"); folded rate
    after 2× the ticks ("long run": does the cylinder hold?); learning curve (first step with training held-out
    shape score ≥ 0.9).
- **Prediction.** Supports H₁: every treatment seed folds ≥ 80% of held-out starts, and each is higher than the
  control with p < 0.05. Refutes H₁: a treatment seed below 50%, or not different from the control.

## 2. Design

Training manipulation, new code (new experiment `lab/experiments/sheet_fold`, nothing existing changed).

| arm | run | sense | steps | warm start | seed |
|---|---|---|--:|---|---|
| treatment | (assigned) | neighbours | 1500 | fresh | run id |
| treatment-2 | (assigned) | neighbours | 1500 | fresh | run id |
| control | (assigned) | self | 1500 | fresh | run id |

Fixed for every arm: sheet 24 × 16 (target radius 24/2π ≈ 3.82), hidden 16, MLP 128, batch 8, Adam lr 2e-3
(×0.3 at 60% and 85%), per-parameter gradient normalisation, ticks per episode uniform in 40–64, start
noise σ = 0.05 on all three axes, each cell updating with probability 0.5 per tick, moves ≤ 0.6 per tick. Loss:
mean squared gap between every pair of cells' distance and the target's (blind to rotation, shift and mirror).
Neither arm ever sees its absolute position or lattice coordinates.

- **Checkpoint selection.** `best_path` (best training held-out shape score: 64 starts, seed 4242) for every arm.
- **Evaluation.** `scripts/eval_heldout.py`: 256 starts, seed 777, three conditions (held-out, rough start, long run).
- **Statistics.** Wilson 95% intervals; two-sided two-proportion z-test, α = 0.05, uncorrected.
- **Stall rule.** Default for the treatment arms. The control runs with `--no-stall-stop`, because its flat
  curve is the expected outcome and it has to be evaluated for the preregistered comparison.
- **Budget.** About 0.3 s per step on CPU, so about 8 min per arm; 3 arms in parallel take about 15–20 min,
  plus about 1 min of evals.
- **Known confounds and limits.** One seed for the control, two for the treatment. The control can't break the
  symmetry between its identical cells (every cell sees the same thing, so they all move alike), so its failure
  is close to certain by construction. The informative part is the treatment's absolute rate and its robustness.
  The start always lies flat in the same plane: the rule's frame isn't tested under rotated starts.
- **Pilot (before this plan, scratch only, not results).** Two short runs to choose the budget: with moves ≤ 0.25
  per tick the sheet stalled half-rolled (edge cells couldn't travel far enough in 56 ticks), so the move limit
  was set to 0.6.

## Amendment 1 (2026-12-17, after the first arms, before the reruns)

The stall rule stopped both first treatment arms (`7fbc` at step 1275, `d96e` at step 725) while they folded
100% of the training held-out starts. Its "solved" mark of 0.99 needs shape error < 0.01 radii, about 10× stricter
than the folded test. The experiment now sets its own mark, `stall_solved = 0.9`, the score of the folded
threshold (shape error 0.1). Replayed on the first arms' real curves, this mark stops neither treatment arm, and
would still stop the flat control at step 300.

Reruns: two new treatment seeds (`treatment-r1`, `treatment-r2`) with exactly the settings above (`sense =
neighbours`, 1500 steps, fresh). The run id is the seed, so these are new seeds, not repeats of `7fbc` / `d96e`.
They are evaluated as planned (256 fresh starts, seed 777, all three conditions) and compared with the control
`49f1`. The prediction and thresholds are unchanged. The first two arms stay reported on their training curves only.
