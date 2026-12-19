# What if the growing mesh had morphogens: hidden channels that spread, leak, or both?

**Verdict:** not supported. All three arms beat the control by small, statistically clear margins but well short of
the preregistered 0.01 radii:

| arm | held-out mean fit | improvement |
|---|--:|--:|
| `a80f` spread only (largest) | 0.1106 | −0.0045 |
| `67d2` both | 0.1121 | −0.0030 |
| `ce35` leak only | 0.1141 | −0.0011 |
| `5c30` control | 0.1152 | — |

No start reached the "shaped" mark (fit < 0.1) in any arm.

## 1. Hypothesis

- **Question.** Does giving the growing mesh a few hidden channels with fixed physics help it shape the capped
  cylinder? The physics: spreading to neighbours, leaking (fading), or both, like morphogens.
- **Background.** This is the original `mesh-grow` setup (cells move themselves).
  - The control `5c30` has a held-out mean fit of 0.115 radii and 0/256 starts under 0.1.
  - A signal travels one neighbour per tick, and only if the rule relays it.
- **The mechanism.**
  - The last 4 of 16 hidden channels are morphogens.
  - Each tick, before the rule runs, they **spread**: 4 substeps, each moving 0.5 of the way to the neighbours'
    mean.
  - Then they **leak**: multiplied by 1 − 0.05.
  - The rule reads them and writes into them like any channel.
  - With both, the decay length is about √(spread × substeps / leak) ≈ 6 neighbours, about half the mesh.
- **Arms** (one variable each, against the same control):
  - **leak:** spread 0, leak 0.05 (a leaky memory, no spreading);
  - **spread:** spread 0.5 × 4, leak 0 (diffusion, no fading);
  - **both:** spread 0.5 × 4, leak 0.05.
- **H₁ (per arm).** The arm's held-out mean fit is at least 0.01 lower than `5c30`'s (≤ 0.105).
- **H₀.** It is not.
- **Expected.** "Both" is best (positional information); "spread" helps by speeding signals; "leak" alone helps
  least.
- **Dependent variables.**
  - *Primary:* held-out mean fit (`eval_heldout.py`, 256 starts, seed 777), Welch's t-test against `5c30`.
    Three comparisons, so they are reported uncorrected and also against α = 0.05 / 3.
  - *Secondary:* shaped share (fit < 0.1), rough start, long run (does a leak make the shape settle?), triangles,
    training curve.

## 2. Methods

| arm | run | morphogens | spread | leak | steps | seed |
|---|---|--:|---|--:|--:|---|
| control | `5c30` (done) | 0 | — | — | 1500 | 0x5c30 |
| leak | `ce35` | 4 | 0 | 0.05 | 1500 | run id |
| spread | `a80f` | 4 | 0.5 × 4 | 0 | 1500 | run id |
| both | `67d2` | 4 | 0.5 × 4 | 0.05 | 1500 | run id |

- **Everything else as in `5c30`:** cylinder, cells-only scoring, ≤ 512 triangles, split at 2.0, cells move
  themselves (≤ 0.6), hidden 16, MLP 128, batch 8, lr 2e-3, ticks 40–64, noise 0.05.
- **Other settings.** `--no-stall-stop`; checkpoint `best_path`.
- **Budget.** Three arms in parallel, about 35–45 min, then about 2 min of evaluation each.
- **Confounds.** One seed per arm. The control was trained earlier, alone on the machine.
- **Process.** No pilot (per the user).

**Evaluation.**
- `eval_heldout.py`: 256 fresh starts, seed 777, each run's `best_path`.
  - Control `5c30`: step 1,200. `ce35`: 1,350. `a80f` and `67d2`: 1,425.
- Welch's t-test on the per-start fits against `5c30`.
- All three arms trained in parallel; the control was trained earlier.
- No deviations from the plan.

## 3. Results

### Primary: held-out mean fit, in radii (lower is better)

| run | arm | mean ± 95% | Δ vs control | p (Welch) | meets −0.01? |
|---|---|---|--:|--:|---|
| `5c30` | control | 0.1152 ± 0.0005 | — | — | — |
| `ce35` | leak | 0.1141 ± 0.0004 | −0.0011 | 2.5e-4 | no |
| `a80f` | spread | **0.1106 ± 0.0003** | **−0.0045** | 3.5e-49 | no |
| `67d2` | both | 0.1121 ± 0.0002 | −0.0030 | 1.3e-26 | no |

All three p-values stay below 0.05 / 3. Shaped (fit < 0.1): 0/256 in every arm.

### Secondary

| run | rough start | Δ | long run (112 ticks) | Δ | longest edge |
|---|--:|--:|--:|--:|--:|
| `5c30` | 0.1165 | — | 0.1261 | — | 3.41 |
| `ce35` leak | 0.1159 | −0.0006 | 0.1239 | −0.0022 | 3.13 |
| `a80f` spread | 0.1123 | −0.0042 | 0.1289 | **+0.0028** | 2.94 |
| `67d2` both | 0.1139 | −0.0026 | **0.1235** | −0.0027 | 3.04 |

All end at 512 triangles.

### Training curves (training held-out fit, 32 starts)

| step | 100 | 250 | 500 | 750 | 1000 | 1250 | 1500 | best |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| `5c30` | 0.221 | 0.132 | 0.127 | 0.119 | 0.117 | 0.116 | 0.115 | 0.114 |
| `ce35` | 0.208 | 0.144 | 0.128 | 0.124 | 0.115 | 0.116 | 0.112 | 0.112 |
| `a80f` | 0.335 | 0.144 | 0.120 | 0.116 | 0.113 | 0.112 | 0.111 | 0.110 |
| `67d2` | 0.199 | 0.135 | 0.127 | 0.119 | 0.115 | 0.114 | 0.112 | 0.112 |

### Added after the report: stability over 512 ticks

Asked for after the write-up, so not preregistered. Same 256 starts (seed 777), grown for 512 ticks, about 9× the
trained length. Fit (radii) every 64 ticks:

| run | 64 | 128 | 192 | 256 | 320 | 384 | 448 | 512 | Δ vs control at 512 | longest edge |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `5c30` control | 0.116 | 0.130 | 0.147 | 0.162 | 0.175 | 0.186 | 0.197 | **0.207** | — | 2.83 |
| `ce35` leak | 0.115 | 0.128 | 0.141 | 0.153 | 0.164 | 0.173 | 0.181 | **0.189** | −0.018 (p 4e-26) | 2.85 |
| `a80f` spread | 0.111 | 0.141 | 0.208 | 0.280 | 0.344 | 0.397 | 0.441 | **0.478** | +0.271 | 4.81 |
| `67d2` both | 0.113 | 0.128 | 0.149 | 0.168 | 0.187 | 0.205 | 0.223 | **0.241** | +0.034 (p 1e-63) | 3.17 |

- **No arm settles.** Every fit keeps rising through 512 ticks, and no start is shaped.
- **Leak alone drifts slowest:** 0.189 at 512, about 9% less drift than the control.
- **Spread alone falls apart:** past about 128 ticks it more than doubles the control's error, and its longest edge
  reaches 4.8.
- **Spread with leak sits in between,** worse than the control past about 192 ticks. The leak slows but does not stop
  the spreading channels' drift.

So the small gain from spreading at the trained length costs badly over long runs. Of the three, only the leak makes
the shape more stable. Still one seed per arm.

## 4. Discussion

**Against the preregistered threshold, H₁ is not supported for any arm.** The largest gain, from spreading, is
under half of 0.01. The tiny p-values reflect 256 evaluation starts per run, not differences between trained rules.
- With one training seed per arm, seed-to-seed variation is not measured here.
- It is plausibly as large as these 0.001–0.005 gaps.
- So the ordering spread > both > leak > control is consistent with a small real effect, but does not establish one.

**The pattern fits a mechanism, weakly.**
- **Spreading** helps most at the trained length (0.1106) and from rough starts. That is consistent with faster
  communication across the mesh.
- **But spreading alone is worse in the long run** (0.1289 against 0.1261): without a leak the channels keep
  evening out, so what cells read drifts after the trained horizon.
- **Adding the leak fixes the long run** (0.1235, the best long run of all) at some cost at the trained length.
  That is consistent with a leak making the field settle.
- **Leak alone does little.**

**Why the gains are small.** The fit floor for this setup is set elsewhere:
- 512 triangles, scored at the cells only;
- the mesh fills its triangle cap by step 25 of training, and every arm ends at 512;
- every arm still has a longest edge near 3, against a split length of 2.

Positional information does not fix a budget limit.

**Limitations.** One seed per arm; uncorrected secondary tests; the control was trained alone and earlier;
checkpoints chosen on a 32-start training held-out set.

## 5. Conclusion and next experiment

Morphogen channels give the growing mesh at most a few thousandths of a radius. Spreading gives the best fit at the
trained length; spreading with a leak gives the most stable shape over twice the ticks. None reaches the mark.

**Next:** measure seed-to-seed variation (two more seeds each of the control and of "both"). That would show
whether a 0.003–0.005 gap is real before building on morphogens.
