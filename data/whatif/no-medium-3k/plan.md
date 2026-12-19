# no-medium-3k — preregistered plan (2026-12-16, before any result)

## 1. Hypothesis

**Question.** Given ten times the training, can a CA with no medium learn the switch's task, or is the
resistive medium needed for it to learn at all?

Follows `no-medium` (runs `9522`, `7af0`, `a455`): at 300 steps neither medium-free CA learned, not even its
one fixed layout, while the switch on its medium did. That budget was small for NCPU-style training (NCPU's
adders took 5,000–10,000 steps) and its fixed phase used 2 episodes per step.

- **H₁ (the medium is needed):** at 3,000 steps the medium-free CA still does not learn: it never solves its
  fixed training layout, and its held-out cases stay at the case-blind level (≤ 30%), below the medium arm.
- **H₀ (the medium only speeds learning):** the medium-free CA learns given the budget — solves the fixed
  layout and clearly leaves the case-blind level on new layouts.
- **Independent variable:** the medium (and with it the architecture each needs). Arm M = the switch on its
  resistive medium, the switch's training. Arm N = the medium-free CA trained the NCPU way
  (`medium="ncpu"`, as `a455`).
- **Primary metric:** held-out cases on 1,024 fresh episodes (eval seed 777; cases 10 and 11).
- **Secondary:** first step at which training accuracy on the fixed layout reaches 1.0 (fixed phase =
  steps 1–1,500); first step with training held-out ≥ 0.5 and ≥ 0.9; case 10 / case 11; layouts solved.
- **Prediction:** H₁ supported if N never reaches training accuracy 1.0 on the fixed layout and scores ≤ 30%
  held-out, with M above it (p < 0.05). H₀ supported if N solves the fixed layout and scores clearly above
  30% (lower Wilson bound > 30%); then the ratio of the two arms' steps to each threshold measures how much
  the medium speeds learning. Anything else is reported as inconclusive.
- **Held fixed:** 3,000 steps; curriculum 50% fixed → random (1,500 + 1,500); batch 16 in both phases
  (`fixed_batch_size=16`, new option; default unchanged); grid 64; 96 run ticks; held-out every 10 steps on
  the same 128 episodes; each arm's own learning rate (M: the switch's 3e-4; N: NCPU's 1e-4), 50-step warm-up,
  gradient clipping 1.0.
- **Confounds:** one seed per arm (seed = run id); the two arms differ in architecture, loss and learning
  rate by necessity (each is its own best-known recipe); the two arms train at the same time on one GPU.

## 2. Design

| arm | medium | recipe | steps | fixed-phase batch | lr |
|---|---|---|---|---|---|
| M | resistive | the switch's | 3,000 | 16 | 3e-4 |
| N | none | NCPU-style (`excitable_ca/ncpu_ca.py`) | 3,000 | 16 | 1e-4 |

Checkpoint: best on the training held-out set (the pipeline's rule, both arms). Evaluation: `whatif.py eval
--only heldout` (seed 777, 1,024 episodes). Statistics: Wilson 95% intervals, two-proportion z-test, α = 0.05.
Budget: arm M ≈ 3.5–4.5 h (≈ 4.1 s/step, slower in parallel), arm N ≈ 45–60 min, evaluation ≈ 2 min.
