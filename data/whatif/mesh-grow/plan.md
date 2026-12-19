# Plan — mesh-grow (preregistered 2026-12-17, before any run)

## 1. Hypothesis

**User's hypothesis:** "we started with a 3d prism of triangles (closed shape) and it learned to approximate the
cylinder by growing more triangles (splitting existing triangles) with non-static edges."

The user's design choices:
- **Split rule:** edge split. An edge is cut at its midpoint, and its two triangles become four, so the mesh
  stays closed with no cracks.
- **Control:** a fixed fine mesh with the same triangle budget.
- **How growth is decided:** asked whether a network should learn the split decisions, the user answered "what
  if we made it auto-split when an edge gets too long". So growth isn't learned directly:
  - after the cells move each tick, every edge longer than 2.0 splits, longest first, at most one split per
    triangle per tick, until the mesh has 512 triangles;
  - the network learns only how the cells (the vertices) move, so the mesh grows wherever the rule stretches it.

**The model.** New experiment `lab/experiments/mesh_grow`:
- **Start:** a triangular prism, 6 vertices and 8 triangles, closed. Sides are 1.3, side diagonals 1.84.
- **Each cell senses** its own 16 hidden numbers and, over the cells it shares an edge with, the mean offset and
  mean hidden state. It also senses how many such neighbours it has, and the mesh's normal at it. That makes 39
  inputs; it never sees its position or the target.
- **Each cell outputs** a hidden-state change and a move of at most 0.6. Half the cells update each tick, at random.
- **New cells** start at the split edge's midpoint with the mean of the two ends' hidden states, so gradients pass
  through splits.
- **Edges are not held** ("non-static").

**Target and fit.**
- **Target:** a closed, capped cylinder along z, radius 24 / 2π = 3.82 and length 15, the sheet-fold cylinder with
  caps. Its surface area is 452.
- **Loss:** each cell's squared signed distance to the cylinder, plus each of 2,048 target surface points' squared
  distance to its nearest cell. The mesh is centred on its area-weighted centre.
- **Fit error:** the RMS of both, in radii. Shaped = fit error < 0.1.
- **References, measured before this plan:**
  - the prism at the start: 1.16;
  - the best a 512-triangle mesh reaches (cells evenly laid on the cylinder, then optimised directly): **0.086**.

- **Question.** Does a closed mesh that grows from a small prism, by splitting its stretched edges, shape itself
  into a cylinder better than the same rule on a mesh with all its triangles from the start?
- **H₁.** The growing mesh's held-out mean fit error is at least 10% lower than the fixed mesh's (Welch t-test
  on per-start fit error, p < 0.05).
- **H₀.** It is not 10% lower.
- **Independent variable.** `grow`: 1 (treatment: prism, auto-split, up to 512 triangles) vs 0 (control: the
  prism subdivided three times to 512 triangles and 258 cells at the same size, no splitting).
- **Dependent variables.**
  - *Primary:* held-out mean fit error (256 fresh starts, seed 777, 56 ticks).
  - *Secondary:*
    - the shaped rate (Wilson intervals, two-proportion z-test);
    - the rough-start (3× noise) and long-run (2× ticks) conditions;
    - triangles at the end;
    - the longest edge;
    - training curves (first step at score ≥ 0.8).
- **Prediction.**
  - Supports H₁: growing fit ≤ 0.9 × fixed fit, p < 0.05.
  - Refutes H₁: otherwise.
  - In the pilot (200 steps): growing 0.156, fixed 0.213.

## 2. Design

| arm | grow | start | triangles | steps | warm start | seed |
|---|---|---|---|--:|---|---|
| grow | 1 | prism, 8 triangles | grows to ≤ 512 | 1500 | fresh | run id |
| fixed | 0 | prism subdivided ×3 | 512 throughout | 1500 | fresh | run id |

Both arms end with the same cell budget: a closed mesh of 512 triangles has 258 vertices.

Everything else is fixed:
- hidden 16, MLP 128;
- batch 8, Adam lr 2e-3 with drops at 60% and 85%, per-parameter gradient normalisation;
- ticks 40–64, start noise σ 0.05, fire rate 0.5, moves ≤ 0.6, split length 2.0.

- **Checkpoint selection.** `best_path` for both arms (best training held-out score, 32 starts, seed 4242).
- **Evaluation.** `eval_heldout.py`: 256 starts, seed 777, three conditions.
- **Statistics.** Welch t on per-start fit error; Wilson intervals and z-tests on the shaped rate. Uncorrected.
- **Stall rule.** The experiment's own (solved mark 0.9).
- **Seeds.** One per arm, following the user's request in the previous experiment to run one seed. So a
  difference can be consistent with H₁ but can't establish it.
- **Budget.** About 0.4–0.5 s/step, so 2 arms in parallel take about 15 min, plus about 2 min of evals.
- **Known confounds.**
  - The two arms differ in their starting meshes' cell density and shape regularity as well as in growth.
  - The fit counts distance to cells (vertices), not to the triangles' surfaces, so spikes cost little.
- **Pilots (before this plan, scratch only).** 200 steps each: growing 0.156 (all 512 triangles by step 50),
  fixed 0.213.
