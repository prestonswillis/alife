# Plan — bend-split (preregistered 2026-12-17, before any run)

## 1. Hypothesis

- **Question.** Does the growing mesh shape the capped cylinder better if it splits edges where its surface bends
  sharply, instead of every edge that stretches past a length?
- **Background.** This is back to the original `mesh-grow` setup.
  - The cylinder target and cells-only scoring.
  - A prism that splits edges longer than 2.0, up to 512 triangles.
  - Its run `1118` reached a best training fit of 0.120 and stalled at step 600.
  - Length splitting spends triangles evenly, so the flat cap and side get as many as the rim, where the shape
    bends most.
- **H₁.** Bend splitting gives a lower held-out mean fit error than length splitting by at least 0.01 (radii).
- **H₀.** It does not.
- **Independent variable.** The split rule.
  - *Control:* split every edge longer than 2.0.
  - *Treatment:* split an edge whose two triangles meet more than 25° from flat, if it is longer than 1.0; also any
    edge longer than 4.0 (a backstop). Sharpest bend first.
- **Dependent variables.**
  - *Primary:* held-out mean fit error (`eval_heldout.py`, 256 starts, seed 777), with Welch's t-test.
  - *Secondary:*
    - shaped share (fit < 0.1), with Wilson intervals and a z-test;
    - rough start and long run;
    - triangles at the end;
    - the longest edge;
    - the training curve.
- **Prediction.**
  - Supported: the treatment's mean is ≤ the control's − 0.01, with p < 0.05.
  - Refuted: otherwise.

## 2. Design

| arm | run | split rule | steps | warm start | seed |
|---|---|---|--:|---|---|
| control | (run id) | length > 2.0 | 1500 | fresh | run id |
| treatment | (run id) | bend > 25° (edge > 1.0), or length > 4.0 | 1500 | fresh | run id |

- **Everything else as in `mesh-grow`'s growing arm:**
  - cylinder target, cells-only scoring;
  - ≤ 512 triangles;
  - hidden 16, MLP 128, batch 8, lr 2e-3, ticks 40–64, noise 0.05;
  - no penalties, no body map, no teacher, no split limit per tick.
- **Other settings.** `--no-stall-stop`; checkpoint `best_path`.
- **Budget.** About 0.4 s/step alone, so about 15–20 min each in parallel, plus about 2 min of evaluation each.
- **Confounds.** One seed per arm. The two rules may end with different triangle counts, so the count is reported.
- **Process.** Per the user, no pilot.
