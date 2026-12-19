# Run ce4d — distance + coverage at lr 5e-5

**Verdict:** holds the fold for 25 steps (0.930, 100% folded), then loses it: 0.705 by step 100, 0% folded. The score itself drives the sheet downhill (plan Amendment 3).

| | |
|---|---|
| run | `ce4d` |
| name | simple score, lr 5e-5 |
| experiment | `sheet-score` · r3-lr5e-5 |
| compared with | `0379` (same score, lr 0.002), `cd34` (start) |
| status | done, 300 steps; not evaluated further |

## Methods
Continue `cd34` step 1,325 on its own protocol (40–64 ticks, scored at the last tick, eval 56), no damage, cap 1,024.
Score: each triangle's distance to the tube + coverage of the tube (gaps under 0.75 free); nothing else.
Learning rate 5e-5 (rounds 1–2 used 0.002, which wrecks `cd34` in one step). See `data/whatif/sheet-score/plan.md`.

## Results
Training held-out (64 starts, 56 ticks): step 0 0.947 (100% folded); step 50 0.861 (0% folded); step 100 0.705 (0% folded); step 150 0.706 (0% folded); step 200 0.723 (0% folded); step 250 0.725 (0% folded); step 300 0.725 (0% folded).
