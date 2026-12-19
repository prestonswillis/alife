# ncpu-setup — preregistered plan (2026-12-17, before any result)

## 1. Hypothesis

**Question.** Does giving the medium-free CA a setup phase — time to see where A, B, P and S are before the
inputs arrive — let it keep working on random layouts?

Follows `no-medium-3k` and `gentle-random`: the NCPU-style CA (`81f0`) learned a self-sustaining front on its
fixed layout (training accuracy 1.0 at step 1,450) but lost it within ~100 steps of random layouts, abruptly
(`81f0`) or gently (`fe5b`), ending at the case-blind level (23–32% held-out). That arm differs from the switch
in two ways: no medium, and no setup phase. The switch configures its routes during a setup phase before
any input arrives; `81f0` had to find the sites and compute at once. This arm adds only the setup phase.

- **H₁ (setup helps):** with a 128-tick setup phase, the CA keeps a working wave on random layouts and its
  held-out score rises clearly above the case-blind level.
- **H₀:** it fails as `81f0` did (wave lost on random layouts, held-out at the case-blind level), or never
  solves the fixed layout.
- **Independent variable:** setup phase — `81f0` 0 ticks; this arm 128 ticks (the switch's setup length), with
  two extra channels marking A's and B's sites (held through setup and run; A's and B's values are 0 during
  setup). The loss reads only run frames.
- **Primary metric:** held-out cases on 1,024 fresh random-layout episodes (seed 777), checkpoint chosen by the
  pipeline's rule (best training held-out).
- **Secondary:** fixed-layout training accuracy and the step it reaches 1.0; the share of cells with channel 0
  > 0 (`cov`) before and after the switch to random layouts (`81f0`: 0.31–0.43 with its wave, 0.01–0.03 after
  it collapsed); case 10 / case 11; layouts solved; the final checkpoint's held-out.
- **Prediction:** H₁ supported if the held-out lower Wilson bound is > 35% (above `81f0`'s best, 31.7%
  [29.0–34.7], and the one-output pattern) with both case 10 and case 11 above 25%. H₀ supported if held-out
  ≤ 32% or one case is below 10%. Otherwise inconclusive.
- **Held fixed (as `81f0`):** NCPU-style CA (16 channels, 5×5 Sobel, 128 hidden, fire rate 0.5, hard clamp,
  random init), masked MSE on every run frame, run length 64–128 in training and 96 in evaluation, Adam lr
  1e-4, batch 16 in both phases, 3,000 steps with 1,500 fixed then random, held-out every 10 steps on the same
  128 episodes.
- **Confounds:** one seed (= run id), and `81f0` itself was a single seed whose breakout took ~950 steps;
  setup adds 128 ticks, so gradients pass through a longer rollout (harder to train, a cost of the
  manipulation, not separable here); the extra A/B site channels are part of the manipulation.

## 2. Design

| run | setup | steps | layouts | lr | batch |
|---|---|---|---|---|---|
| new | 128 ticks, sites only | 3,000 | 1,500 fixed → random | 1e-4 | 16 |

Comparison: `81f0` (no setup), same settings, already evaluated (step 1,410 selected: 31.7%; step 1,450: 30.0%).
One arm at a time, at the user's request; `63ef` (the switch on its medium) was stopped at step 1,410 to free
the GPU. Budget: ≈ 2× `81f0`'s ticks per step, ≈ 3–5 h alone; evaluation ≈ 2 min.
