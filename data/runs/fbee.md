# Run fbee — surface score, 56-tick runs, batch 32

**Verdict:** pending — round 9 of the search for a simple address-free score (`sheet-score`).

| | |
|---|---|
| run | `fbee` |
| name | surface score, batch 32 |
| experiment | `sheet-score` · round 9 |
| compared with | `7c03` (batch 8, lr 5e-5), `cd34` |
| status | training, 300 steps |

## Methods
As `7c03` (continue `cd34`; 56-tick runs; gradient through the last 16 ticks; plain surface score) with batch 32, lr 5e-5.
Tests whether `7c03`'s drift after step 25 is batch noise. See `data/whatif/sheet-score/plan.md` Amendment 8.

## Results
Pending: training.
