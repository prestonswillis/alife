# Run f441 — surface score without damage

**Verdict:** H₀ — the surface score, not the damage, broke `3457`: with nothing torn, 0% of held-out sheets fold (error 0.211, vs `3457`'s 0.236 and `cd34`'s 0.081).

| | |
|---|---|
| run | `f441` (job `278fbd43`) |
| name | surface score, no tears |
| experiment | `sheet-plane` · no-damage arm |
| compared with | `3457` (same, with damage) · `cd34` (the start) |
| status | done, 1,500 steps; best step 950 (score 0.794) |

## 1. Hypothesis
- **Question.** Did the new surface score break `3457`, or the damage?
- **H₁.** Without damage the surface score keeps the sheet folded: held-out folded ≥ 50%. That would mean the damage broke `3457`.
- **H₀.** Held-out folded stays near `3457`'s 0%. That would mean the score did.
- Independent variable: damage (heal 0.5 in `3457` → 0 here). Primary measure: held-out folded (error < 0.1 and ≥ 95% of the tube covered).

## 2. Methods
| run | damage | everything else |
|---|---|---|
| `3457` | corner torn in half the sheets | from `cd34` step 1,325; surface score; 64–128 ticks, every 8th tick of the second half scored; cap 1,024; 1,500 steps |
| `f441` | none | same |

Checkpoint: best on the training held-out set. Evaluation: 256 starts, seed 777, 96 ticks; held-out, 3× noisier start, twice as long, torn corner. One seed per run.

## 3. Results
256 starts, seed 777, 96 ticks (192 for the long run).

| condition | `f441` folded | `f441` error | `f441` covered | `3457` folded | `3457` error | `3457` covered | `cd34` folded | `cd34` error | `cd34` covered |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| held-out | 0% | 0.211 | 93.5% | 0% | 0.236 | 94.1% | 99.2% | 0.081 | 99.8% |
| rough start | 0% | 0.224 | 88.7% | 0% | 0.242 | 90.9% | 57.8% | 0.098 | 97.4% |
| long run | 0% | 0.275 | 75.7% | 0% | 0.244 | 90.8% | 0% | 0.137 | 91.1% |
| torn corner | 0% | 0.229 | 88.5% | 0% | 0.247 | 87.4% | 7.4% | 0.165 | 83.9% |

- 0 of 256 folded in every condition (95% interval 0–1.5%).
- It grows to the 1,024-triangle cap in every condition (`cd34`: about 750).
- Training curve: 0.919 at step 0 (`cd34`), 0.605 by step 100, best 0.794 at step 950, 0.745 at the end; 0% folded on the training held-out set at every checkpoint after step 0. This matches `3457` (0.657 at step 25, best 0.765).

## 4. Discussion
Removing the damage changed little: error 0.211 vs 0.236, same 0% folded, same over-growth to the cap. So the surface score
itself pulls the sheet away from the fold that `cd34` already had. The first 100 steps undo it, before damage could matter.

Likely mechanisms, not tested: coverage rewards growth without limit until the cap, and the area penalty (weight 1) is too
weak to stop it, so the extra surface buckles; the per-tick alignment by the longest direction may flip while the sheet
grows, moving the target under it. Without the damage, the sheet heals a torn corner no better than `3457` did
(0% vs 0%); `cd34` refolds 7.4%.

One seed; the best-checkpoint rule picks the highest training score, which was still far below the start.

## 5. Conclusion and next experiment
The surface score as built is the problem. The most informative next run: the same no-damage continuation with the
area weight raised (e.g. 10) so growth stops near the tube's area, which tests the over-growth explanation directly.
