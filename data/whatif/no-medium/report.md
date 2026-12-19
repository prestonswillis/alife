# What if the switch had no medium?

**Verdict:** supported within the switch's task and 300-step budget — neither medium-free CA learned it. With the switch's own training the plain CA scored 0.0% on 1,024 fresh held-out episodes (95% CI 0.0–0.4%); trained the NCPU way (5×5 perception, ±1 inputs, per-frame MSE) a second medium-free CA, `a455`, scored 23.8% (21.3–26.5%), what a case-blind model gets by chance. The same switch on its resistive medium, `9522`, scored 55.7% (52.6–58.7%; z = 28.1 and 14.7). Neither medium-free CA solved even the one fixed layout it trained on, which `9522` solved by step 110.

| | |
|---|---|
| run | `7af0` (job `e41aadb1`) |
| name | Plain CA · no medium |
| experiment | `no-medium` · treatment arm |
| compared with | `9522` (control: resistive medium, same settings); `a455` (no medium, NCPU-style training) |
| status | done, 300 / 300 steps |
| checkpoint | `route_7af0_gen300_0.0000_cov0.010.pt` (best on training held-out; every check tied at 0) |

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

## 2. Methods

| arm | run | medium | steps | start |
|---|---|---|---|---|
| control | `9522` (done) | resistive | 300 | fresh |
| treatment | new | none | 300 | fresh |

Checkpoint: best on the training held-out set (same rule as `9522`). Evaluation: `whatif.py eval --only
heldout` (seed 777), `whatif.py compare` (Wilson 95% intervals, two-proportion z-test, α = 0.05).
Budget: ~20–25 min training, ~1 min evaluation.

**Architecture of the treatment arm** (deviation from the first plan, recorded before this run started): (2026-12-16, before any result of the new arm)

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

**Added third arm, `a455`** (recorded in plan.md after this run's result, before its own): a medium-free CA trained the NCPU way (Zhechev & Walas, arXiv 2611.32750) — radius-4 input discs with bit 0 = −1, P and S marker discs, own value + 5×5 Sobel perception, 128 hidden units, 16 channels, random init, cell values in [−1, 1], stochastic updates (p = 0.5), rollout length uniform in 64–128 (96 at evaluation), MSE of channel 0 over the P and S discs at every frame against +0.99 / −1, Adam lr 1e-4; the switch's batch, curriculum, lr warm-up and gradient clipping kept. Code `excitable_ca/ncpu_ca.py`. Checkpoint by the same rule: `route_a455_gen280_0.0234_cov0.984.pt`.

**Evaluation:** `scripts/eval_fresh.py`, 1,024 episodes (512 random layouts × cases 10 and 11), layout seed 777 — the same file format and episodes as `9522`'s `eval_9522_gen300_fresh.json`. **Statistics:** Wilson 95% intervals; two-proportion z-test, α = 0.05, uncorrected. (`whatif.py compare` found no rows for these two runs, so the same test was computed directly from the two eval files; `data/whatif/no-medium/compare.json`.)

## 3. Results

### Primary: held-out on 1,024 fresh episodes

| metric | `9522` resistive medium | `7af0` no medium, switch training | `a455` no medium, NCPU training | `9522` vs `7af0` | `9522` vs `a455` |
|---|--:|--:|--:|--:|--:|
| **held-out cases** | **55.7%** [52.6–58.7] | **0.0%** [0.0–0.4] | **23.8%** [21.3–26.5] | z = 28.1, p ≈ 9e-174 | z = 14.7, p ≈ 5e-49 |
| case 10 (P should fire) | 72.3% [68.2–76.0] | 0.0% [0.0–0.7] | 28.3% [24.6–32.4] | z = 24.1 | z = 14.1 |
| case 11 (S should fire) | 39.1% [34.9–43.4] | 0.0% [0.0–0.7] | 19.3% [16.1–23.0] | z = 15.8 | z = 6.9 |
| layouts solved | 27.3% [23.7–31.4] | 0.0% [0.0–0.7] | 1.6% [0.8–3.1] | z = 12.7 | z = 11.7 |

Reference points for a model that can't tell the cases apart: always firing both outputs (or neither) scores 0%; firing exactly one, the same one every time, scores 50% (one case right); random independent outputs score 25% of cases and 6.25% of layouts.

**What `a455` does:** its P and S disc means sit around 0, the firing line, whatever the case (median 0.009 when an output should fire, 0.008 when not), so each output's sign is close to a coin flip: 23.8% of cases and 1.6% of layouts, at or below the random-output reference. Its 128-episode training held-out score swung between 0.8% and 50% — the 43–50% points (steps 50–110, and 42% at step 300) are one output fixed on, right on one case and wrong on the other (e.g. step 80: case 10 0%, case 11 100%). On its fixed training layout its accuracy stayed at 0.25–0.50 throughout the fixed phase.

**What 7af0 does instead:** P and S both fire, barely, in every episode — readout peaks 0.062–0.068 whether an output should fire or not, just over the 0.05 threshold — so every episode has one output wrong. The control separates them (median peak 0.092 when it should fire, 0.042 when not).

### Training curves (128-episode training held-out, random layouts; training accuracy on the training layouts)

| step | `9522` held-out | `7af0` held-out | `9522` training acc. | `7af0` training acc. |
|---|--:|--:|--:|--:|
| 20 | — | 0.000 | 0.50 (fixed) | 0.50 (fixed) |
| 50 | 0.29 | 0.000 | 0.50 (fixed) | 0.50 (fixed) |
| 80 | — | 0.000 | 0.75 (fixed) | 0.50 (fixed) |
| 110 | — | 0.000 | **1.00** (fixed) | 0.50 (fixed) |
| 140 | 0.34 | 0.000 | 1.00 (fixed) | 0.50 (fixed) |
| 290–300 | 0.52 | 0.000 | (random) | 0.50 (random) |

`7af0`'s loss reached 0.637 by step ~80 and stayed there to step 300. At step 150, B's bit changed the readout channel in only ~24 cells, all within a few cells of B; P is 16 cells from B and 28 from A on the fixed layout.

## 4. Discussion

**H₁ is supported, now against two medium-free training recipes.** Trained the NCPU way — the choices that let NCPU's plain NCAs learn gates without a medium — the CA still never separated case 10 from case 11, on new layouts or on its one fixed layout, while `9522` did. For `7af0` alone: the treatment never left chance, on fresh layouts or on the one layout it trained on, while the control learned the fixed layout fully and reached 55.7% on new ones. The gap (−55.7 pts, intervals far apart) is far beyond eval sampling error.

**Mechanism.** In the switch, A's and B's pulses become waves that cross the grid at full strength from the first tick, so the outputs depend on the inputs before any learning, and the gradient has a path from P and S back to the CA cells along the way. Without the medium the CA must build that path itself; at initialisation an input's effect fades within a few cells (≈1e-12 at P in the earlier standalone measurement), so P and S see nothing that differs between cases. The weighted loss (missed fires count double) then makes "fire both, barely" the best case-blind answer, and that plateau is where `7af0` stayed.

**What this does not show.** Two medium-free recipes failing is not proof that none can succeed. NCPU's plain NCAs learn gates on small fixed grids (28×48, inputs on the left, outputs on the right) in ~35–116 steps with batch 16; here the CA had 150 fixed steps at the switch's fixed-phase batch of 2 episodes, then random layouts of A, B, P and S anywhere on a 64×64 torus, at NCPU's small learning rate (1e-4), within 300 steps. NCPU's 8-bit adders needed 5,000–10,000 steps. So the result is: on this task and budget, the medium is what makes the CA learnable at all; whether a medium-free CA would get there with ~10× the steps, a larger fixed-phase batch or a closer fixed layout is open.

**Limitations.** One seed per arm; the NCPU arm keeps the switch's batch (2 in the fixed phase) and step budget rather than NCPU's, and selection by the pipeline's rule picked step 280, while the step-300 checkpoint scored 42% on the training held-out (the one-output-fixed pattern, not discrimination); (the control's 55.7% is itself only ~6 pts above where it would sit at chance on balanced accuracy); 300 steps; the readout and the setup phase necessarily differ between arms; checkpoint selection was a tie at 0 for the treatment (the last one was used); z-tests uncorrected.

## 5. Conclusion and next experiment

Removing the resistive medium from the switch, with the rest of its training setup unchanged, left the CA unable to learn at all — not even its one fixed training layout — while the same setup with the medium solved that layout by step 110 and reached 55.7% on new layouts. A second medium-free CA trained the NCPU way also failed (23.8%, chance for a case-blind model). This is consistent with the medium supplying the long-range signal path that makes the task learnable in this budget. The most informative follow-up is a budget test: the NCPU-style arm at 3,000 steps with NCPU's batch of 16 on the fixed layout, against the medium at the same budget — if it still can't solve even the fixed layout, the medium is needed in a strong sense; if it learns, the medium's advantage is speed of learning, by a factor that run would measure.
