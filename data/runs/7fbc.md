# Run 7fbc — neighbour sensing (treatment)

**Verdict:** stopped — stalled at step 1275 of 1500 (no learning): best score 0.968 over the last 300 steps vs 0.953 before (needs +0.02). It had already solved the task; the full report is in the notes of run `ca89`.

| | |
|---|---|
| run | `7fbc` (job `59f947a5`) |
| name | Sheet fold · senses |
| experiment | `sheet-fold` · treatment arm |
| compared with | `49f1` (control); `ca89` (evaluated treatment) |
| status | stopped as stalled at step 1275 of 1500 |

## 3. Results

Not evaluated (stopped by the stall rule). Training curve (training held-out set, 64 starts, seed 4242):
best shape score **0.968** at step 1225 (shape error 0.032 radii, seam gap 1.11); first score ≥ 0.9
at step 625; folded ≥ 90% from step 925; **100% folded** at its last check. It was stopped because the stall
rule's solved mark was then 0.99, which a score of 1 − shape error can't reach on a solved task (Amendment 1 fixed
this). Its best checkpoint `data/fold_7fbc_gen1225_0.9678.pt` plays in the viewer.
