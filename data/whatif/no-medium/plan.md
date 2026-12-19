# no-medium — preregistered plan (2026-12-16, before any result)

## 1. Hypothesis

**Question.** Does the wave switch need its resistive medium to learn, or can its CAs do the job alone?

- **H₁:** without the medium the switch does not learn: held-out cases stay at chance, below the medium
  control `9522`.
- **H₀:** the switch learns as well without the medium (no difference from `9522`).
- **Independent variable:** the medium. Control = resistive (default, run `9522`, already trained and
  evaluated). Treatment = `medium="none"`.
- **What "none" means:** nothing travels between cells; each tick the medium holds only the sources (the
  setup beacons at P, A, B, S, and A's and B's pulses), so each input is visible only at its own site. Two
  changes make this arm possible at all, and are the only other differences: P and S read the run CA's
  hidden channel 0 through a sigmoid (the same decoder, firing above 0.5) instead of the medium, and the run
  CA starts from the setup CA's hidden state (without the medium's wires it is the only record of where P
  is). A fresh no-medium model starts with P always firing; the fresh control starts with P never firing —
  both score 50% on cases 10 and 11.
- **Primary metric:** held-out cases on 1,024 fresh episodes (eval seed 777, random layouts, cases 10 and 11).
- **Secondary:** case 10 and case 11 separately; training curve on the 128-episode training held-out.
- **Prediction:** support = treatment ≤ 55% and below `9522` (55.7%, CI 52.6–58.7%) with p < 0.05.
  Refute = treatment ≥ `9522`.
- **Held fixed:** every other setting, copied from `9522`: grid 64, 300 steps, batch 16, lr 3e-4 (50-step
  warm-up), curriculum 50% fixed → random, 128 warm-up ticks, 96 run ticks, hidden 16, mlp 64, fn weight 2.
- **Confounds:** one seed per arm (seed = run id); the control itself is only ~6 points above chance at 300
  steps, so the room for a difference is small; the readout differs by necessity.

## 2. Design

| arm | run | medium | steps | start |
|---|---|---|---|---|
| control | `9522` (done) | resistive | 300 | fresh |
| treatment | new | none | 300 | fresh |

Checkpoint: best on the training held-out set (same rule as `9522`). Evaluation: `whatif.py eval --only
heldout` (seed 777), `whatif.py compare` (Wilson 95% intervals, two-proportion z-test, α = 0.05).
Budget: ~20–25 min training, ~1 min evaluation.

## Deviation (2026-12-16, before any result of the new arm)

The first treatment arm, `3d5d`, kept the switch's model and only stopped transport in its medium: the
setup CA still read beacons through the (now inert) medium, the run CA still output conductances and
thresholds that did nothing, and P read a hidden channel. On the user's correction that was replaced by a
separate architecture, `excitable_ca/plain_ca.py` (`medium="none"` now builds it):

- **Setup phase kept, no beacons:** a setup CA reads the P, A, B and S sites directly (3×3 markers, one
  channel each, held for 128 ticks).
- **Run phase:** a run CA starts from the setup CA's hidden state and sees A's and B's pulses (their bits on
  their sites).
- **Outputs:** both CAs output only their hidden-state update. P and S read the run CA's hidden channel 0
  through a sigmoid offset so a fresh model starts silent (0.01), decoded by the switch's own decoder
  (fires above 0.05). Same CA type and initialisation as the switch's config and run CAs.

`3d5d` was stopped at step 240 (held-out cases 0.000 throughout) and is not part of the analysis. Everything
else in this plan — settings, 300 steps, prediction, evaluation — is unchanged.

## Added arm: NCPU-style training (2026-12-16, after `7af0`'s result, before this arm's)

`7af0` failed with the switch's own training choices. To test whether that failure is the medium's absence
or those choices, a second medium-free arm is trained the way the NCPU paper trains plain NCAs to logic
gates (Zhechev & Walas, arXiv 2611.32750, section III), on the same task, layouts, curriculum (150 fixed
steps, then random), 300-step budget and held-out episodes: `medium="ncpu"`, `excitable_ca/ncpu_ca.py`.

- inputs as radius-4 discs, bit 1 = +1 and bit 0 = −1; P's and S's sites as two held marker discs
- perception: own value + 5×5 Sobel x/y; one hidden layer of 128; 16 channels; random init; cell values in [−1, 1]
- stochastic updates (fire rate 0.5); rollout length uniform in 64–128 per training step, 96 at evaluation
- loss: MSE of channel 0 over the P and S discs at every frame against +0.99 (fire) / −1 (silent)
- an output is on when its disc mean is positive on the last tick
- Adam lr 1e-4 (NCPU's); the switch's batch, 50-step lr warm-up and gradient clipping kept

**Prediction for this arm:** if the medium is needed, it also stays ≤ 55% on held-out cases and below `9522`
(p < 0.05). If it reaches or beats `9522`, the medium is not needed for this task — what failed in `7af0`
was the training setup. A result in between (above chance but below `9522`) is reported as such.
