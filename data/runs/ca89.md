# What if a neural CA could learn to fold a flat sheet into a cylinder?

**Verdict:** supported, with one reservation. The evaluated folding seed `ca89` rolled **256 of 256** fresh
starts into closed cylinders (95% CI 98.5–100%), against **0 of 256** for the no-neighbour control (p ≈ 2e-113). It
did the same from 3× rougher starts and held the shape for twice the ticks. Three of the four folding seeds learned
the fold; the fourth (`513a`) hadn't folded any start when the stall rule stopped it at step 525.

| | |
|---|---|
| run | `ca89` (job `654ed6b2`) |
| name | Sheet fold · senses r1 |
| experiment | `sheet-fold` · treatment-r1 arm |
| compared with | `49f1` (control); other folding seeds `7fbc`, `d96e`, `513a` |
| status | done, 1,500 steps; evaluated |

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

## 2. Methods

Training manipulation, new code (new experiment `lab/experiments/sheet_fold`, nothing existing changed).

| arm | run | sense | steps | warm start | seed | outcome |
|---|---|---|--:|---|---|---|
| treatment | `7fbc` | neighbours | 1500 | fresh | 0x7fbc | stopped at 1275 (old mark 0.99), solved |
| treatment-2 | `d96e` | neighbours | 1500 | fresh | 0xd96e | stopped at 725 (old mark 0.99), solved |
| treatment-r1 | `ca89` | neighbours | 1500 | fresh | 0xca89 | ran all 1500; **evaluated** |
| treatment-r2 | `513a` | neighbours | 1500 | fresh | 0x513a | stopped at 525 (mark 0.9), not folding |
| control | `49f1` | self | 1500 | fresh | 0x49f1 | ran all 1500 (no stall stop); **evaluated** |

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

**Amendment 1 (written before the reruns).** The stall rule stopped both first treatment arms (`7fbc` at step 1275, `d96e` at step 725) while they folded
100% of the training held-out starts. Its "solved" mark of 0.99 needs shape error < 0.01 radii, about 10× stricter
than the folded test. The experiment now sets its own mark, `stall_solved = 0.9`, the score of the folded
threshold (shape error 0.1). Replayed on the first arms' real curves, this mark stops neither treatment arm, and
would still stop the flat control at step 300.

Reruns: two new treatment seeds (`treatment-r1`, `treatment-r2`) with exactly the settings above (`sense =
neighbours`, 1500 steps, fresh). The run id is the seed, so these are new seeds, not repeats of `7fbc` / `d96e`.
They are evaluated as planned (256 fresh starts, seed 777, all three conditions) and compared with the control
`49f1`. The prediction and thresholds are unchanged. The first two arms stay reported on their training curves only.

**Stall rule, and what it stopped.**
- First arms (solved mark 0.99): `7fbc` at step 1275 and `d96e` at step 725, both while folding 100% of the
  training held-out starts. The score is 1 − shape error, so a solved run levels off below 0.99. That was the
  plan's mistake, fixed by Amendment 1.
- Reruns (mark 0.9): `513a` at step 525 (best 0.760 over the last 300 steps vs 0.746 before). `ca89` ran to the end.
- Control: `--no-stall-stop`, as planned.
- Stopped arms aren't evaluated.

**Deviations from plan.md.**
- The preregistered test (256 fresh starts) exists for one folding seed (`ca89`) instead of two.
- Two first-round arms failed to launch because three freezes of the same code collided. They were relaunched
  unchanged, and the collision is now fixed in `lab/freeze.py`.

## 3. Results

**Primary metric: folded rate on 256 fresh starts (seed 777).**

| condition | control `49f1` | treatment `ca89` | Δ pts | p |
|---|--:|--:|--:|--:|
| held-out | 0/256 = 0.0% [0.0–1.5] | 256/256 = 100.0% [98.5–100.0] | +100.0 | 2.3e-113 * |
| rough start | 0/256 = 0.0% [0.0–1.5] | 256/256 = 100.0% [98.5–100.0] | +100.0 | 2.3e-113 * |
| long run | 0/256 = 0.0% [0.0–1.5] | 256/256 = 100.0% [98.5–100.0] | +100.0 | 2.3e-113 * |

`[lo–hi]` = 95% Wilson interval · two-sided two-proportion z-test · * = p < 0.05 (3 tests, uncorrected; every
one would survive any correction)

**Secondary: how close and how closed (`ca89` vs control, 256 starts each).**

| condition | ticks | start noise σ | `ca89` shape error (radii) | `ca89` seam gap (spacings) | control shape error | control seam gap |
|---|--:|--:|--:|--:|--:|--:|
| held-out | 56 | 0.05 | 0.0258 ± 0.0048 | 1.05 ± 0.11 | 1.509 | 23.00 |
| rough start | 56 | 0.15 | 0.0309 ± 0.0050 | 1.07 ± 0.12 | 1.510 | 23.00 |
| long run | 112 | 0.05 | 0.0247 ± 0.0048 | 0.85 ± 0.09 | 1.509 | 23.00 |

The worst of `ca89`'s 768 evaluated sheets was still well inside the folded test: mean shape error 0.025–0.031 ±
0.005 radii, against the 0.1 limit. After 112 ticks the shape was no worse (0.025) and the seam a little tighter
(0.85), so the cylinder holds rather than overshooting or unrolling.

**Training curves (training held-out set: 64 starts, seed 4242; every arm, including the unevaluated ones).**

| arm | run | ran to step | best shape score | its shape error | folded at last check | first score ≥ 0.9 | first folded ≥ 90% |
|---|---|---|--:|--:|--:|--:|--:|
| treatment-r1 | `ca89` | 1500 (done) | 0.975 (step 1400) | 0.025 | 100% | 675 | 850 |
| treatment | `7fbc` | 1275 (stalled) | 0.968 (step 1225) | 0.032 | 100% | 625 | 925 |
| treatment-2 | `d96e` | 725 (stalled) | 0.932 (step 625) | 0.068 | 100% | 425 | 425 |
| treatment-r2 | `513a` | 525 (stalled) | 0.760 (step 300) | 0.240 | 0% | never | never |
| control | `49f1` | 1500 (done) | 0.000 (step 0) | 1.509 | 0% | never | never |

## 4. Discussion

**H₁ against H₀.** On the preregistered test the evidence is as strong as 256 starts can give: 100% vs 0%, with
intervals [98.5, 100] and [0, 1.5]. The folding seeds that ran long enough (`ca89`, `7fbc`, `d96e`) all reached
100% folded on the training set, so the result isn't one lucky seed. But `513a` shows it isn't guaranteed either:
it curled the sheet partway (shape error ≈ 0.25 radii) and was stopped at step 525, before the point where `7fbc`
first passed 0.9 (step 625). Whether it would have got there is unknown. Training-seed variance is the main
uncertainty here: of 4 seeds, 3 solved and 1 is unknown.

**Mechanism.** No cell knows where it is on the sheet. It senses whether each of its 8 neighbours exists (so it
knows when it is on an edge, and which one) and where they sit relative to it. A cylinder asks the same bend of
every cell in one lattice direction and none in the other, which is a local property, so one shared rule can
produce it, with the edges as boundary conditions. Nothing tells the two long edges to meet; they meet because the
right bend everywhere adds up to a closed circle. That the seam closes to about 1 spacing, and stays closed for twice
the trained ticks, says the rule has the curvature right rather than reaching for the edges. The control can't do
any of this: its cells all sense the same thing, so they all move alike and the sheet never bends (its shape error
stays 1.509, the flat sheet's). Its failure is close to certain by construction, so the comparison mainly rules out
the fold being an artefact of the loss or the metric. The informative results are the treatment's absolute rate and
its robustness.

**Limitations.**
- One evaluated folding seed. The other three folding seeds have training curves only, and one of them didn't fold.
- The start always lies flat in the same plane, and cells sense offsets in world coordinates, so the rule may rely
  on that frame (untested).
- One sheet size (24 × 16) and one target radius, set by the width. The rough start is 3× the training noise,
  still small (σ = 0.15).
- The move limit (0.6 per tick) was picked on a pilot of this task, before the plan.
- The checkpoint was picked on the training held-out set (seed 4242); the test set (seed 777) was never used to
  choose anything.

## 5. Conclusion and next experiment

A neural CA can learn a purely local rule that folds a flat sheet of cells into a closed cylinder in 3-D. Its cells
know nothing about where they are; they sense only their neighbours. The evaluated seed folded every fresh start,
from rougher starts too, and held the shape. Cells that can't sense their neighbours never fold. One seed in four
didn't learn it before being stopped, so learning it is likely but not certain.

**Next:** start from randomly rotated sheets (train and test). That tests whether the rule folds by sensing the
sheet's own geometry or relies on the fixed world frame, which is the main open question about how general it is.
