# nca-xor — preregistered plan (2026-12-16, before any result)

## 1. Hypothesis

**Question.** Can a neural CA on its own, with no medium, compute XOR of inputs A and B and read it out at P,
with A, B and P placed at random in every episode?

- **System:** a 64×64 periodic grid of identical cells; each runs the same small network (Mordvintsev-style NCA:
  fixed perception = identity, Sobel x/y, Laplacian; per-cell MLP; residual update of 16 hidden channels). No
  medium, no physics: cells talk only through their hidden state, one cell per step.
- **Inputs:** three site channels mark where A, B and P are (3×3 each, present in every case), and one value
  channel carries the bits at A's and B's sites, held for the whole episode.
- **Readout:** hidden channel 0, averaged over P's 3×3 window and the last 8 of 96 steps, is P's logit; P should
  fire iff exactly one of A, B is on.
- **H₁:** the NCA solves it on new layouts: held-out **cases** ≥ 95% (fraction of episodes with P right).
- **H₀:** held-out cases < 95%.
- **Independent variable:** none within the arm (one training arm). References: chance (50%), the best
  single-input or OR rule (75%), the untrained NCA (evaluated), and V1's medium-based XOR, run `8706`
  (100% on 32 episodes, but read anywhere on the grid).
- **Primary metric:** held-out cases on 1,024 fresh episodes (256 layouts × 4 cases, seed 777; layouts never
  seen in training).
- **Secondary:** layouts solved (all 4 cases right), each case (00, 01, 10, 11), and accuracy by A–P / B–P
  distance; training curve (first step with training held-out ≥ 0.95).
- **Prediction:** support = cases ≥ 0.95; refute = cases < 0.95 (clear refutation if the Wilson upper bound < 0.95).
- **Confounds/limits:** one seed (= run id); one grid size; 96 steps lets information cross up to 96 cells, more
  than the largest periodic A–P distance (≈ 45); the medium-based reference used a different readout and test set.

## 2. Design

One fresh training arm; references need no training.

| arm | system | training |
|---|---|---|
| treatment | NCA alone | 1,000 steps, batch 8 layouts × 4 cases, Adam lr 2e-3 (×0.3 at 60% and 85%), per-parameter gradient normalisation, hidden state bounded to [−3, 3] |
| reference | untrained NCA | — |

Sites are placed uniformly at random on the torus, at least 8 cells apart. **Loss:** class-balanced BCE on P's
logit. **Checkpoint:** best on a 128-episode training held-out set (bank seed 4242). **Budget:** ~25–30 min
training + ~2 min eval. **Statistics:** Wilson 95% intervals; z-test against the untrained NCA.
