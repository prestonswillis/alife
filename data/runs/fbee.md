# Run fbee — surface score, 56-tick runs, batch 32

**Verdict:** drifts like `7c03` (0.968 at step 25, 0.904 at 75) — so the drift is the step size, not batch noise; stopped by me at ~step 80, not evaluated. Report: `0663`.

| | |
|---|---|
| run | `fbee` |
| name | surface score, batch 32 |
| experiment | `sheet-score` · round 9 |
| compared with | `7c03` (batch 8, lr 5e-5), `cd34` |
| status | stopped at ~step 80 of 300 |

## Methods
As `7c03` (continue `cd34`; 56-tick runs; gradient through the last 16 ticks; plain surface score) with batch 32, lr 5e-5.
Tests whether `7c03`'s drift after step 25 is batch noise. See `data/whatif/sheet-score/plan.md` Amendment 8.

## Results
Training held-out: step 0 0.947 (100% folded); step 25 0.968 (100% folded); step 50 0.953 (100% folded); step 75 0.904 (50% folded).
