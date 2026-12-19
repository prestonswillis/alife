# Plan — shrink-teacher (preregistered 2026-12-17, before the run)

## 1. Hypothesis

- **Question.** Does showing the growing mesh a reversed local-shrink path of the fitted figure while it trains,
  as a teacher at every size, improve how well it grows the figure from the seed alone?
- **The teacher.**
  - The figure was fitted directly (no NCA; surface fit 0.029).
  - It was then shrunk by local rules: each cell moves 2% toward its neighbours' mean, the 12 shortest edges merge
    per step, cells with 3 neighbours are removed, and each step is rescaled so triangles keep their size.
  - It was recorded at 65 sizes, from 2,048 down to 8 triangles: `data/scans/00249_35/shrink_path.pt`.
  - In training, every 4 ticks each mesh adds the symmetric squared distance between 1,024 points on its surface
    and the path's points at its own triangle count (both centred), weighted 1.0.
  - Evaluation does not use the teacher: the mesh grows from the seed alone, scored as before.
- **Known before the run.** The path keeps the legs apart until about 100 triangles, but it fills the arm–torso
  gap as it shrinks (4% at 2,048 triangles, 14% at 1,300, 33% at 526). So it cannot teach separated arms at
  intermediate sizes.
- **H₁.** Held-out surface fit is lower than `4a8c`'s by at least 0.003 (0.038 → ≤ 0.035), with intervals not
  overlapping.
- **H₀.** It is not lower by 0.003.
- **Independent variable.** `teacher` / `teacher_weight`: none (`4a8c`) vs the shrink path ×1.0.
- **Dependent variables.**
  - *Primary:* held-out mean surface fit (256 starts, seed 777) with a 95% t-interval.
  - *Secondary:*
    - the arm–torso gap filled, on 64 starts, the same box as `lineage-tags`;
    - the leg gap;
    - volume overlap, worst 5%, area;
    - rough start and long run;
    - the training curve, including the first step below 0.05 (`4a8c`: 800).
- **Prediction.**
  - Supported: the fit is ≤ 0.035 with non-overlapping intervals.
  - Refuted: otherwise.
  - Expected for the arms: no improvement over `4a8c`'s 13%, given the path.

## 2. Design

| arm | run | teacher | steps | warm start | seed |
|---|---|---|--:|---|---|
| control | `4a8c` (mesh-scan, already trained) | none | 1500 | fresh | 0x4a8c |
| treatment | (run id) | shrink path ×1.0, every 4 ticks | 1500 | fresh | run id |

- **Everything else as in `4a8c`:**
  - surface scoring, edge penalty 0.05, area penalty 0.1;
  - 24 splits a tick, averaged body map (3 channels), ≤ 2,048 triangles, split length 1.0;
  - hidden 16, MLP 128, batch 8, lr 2e-3, ticks 40–64, noise 0.05.
- **Other settings.** `--no-stall-stop`; checkpoint `best_path`.
- **Budget.** Runs in parallel with `a370` (`lineage-tags`), so both are slower. Expect about 60–70 min.
- **Confounds.** One seed per arm. The control was trained earlier with a different seed. The teacher was built
  from a direct fit to the same scan.
- **Process.** Per the user, no pilot.
