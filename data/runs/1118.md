# What if a closed prism grew into the cylinder by splitting its stretched edges?

**Verdict:** inconclusive.
- **Primary (not measured):** the stall rule stopped both arms before 1,500 steps, so neither was evaluated.
- **Training curves only:** the growing mesh got closer to the cylinder than the fixed fine mesh. Its best fit
  error was **0.120** against **0.151**, 21% lower; the 512-triangle best is 0.086.
- **Caveat:** that comparison is on the 32 training held-out starts, one seed each, not the preregistered test.

| | |
|---|---|
| run | `1118` (job `7887c3d0`) |
| name | Mesh grows from prism |
| experiment | `mesh-grow` · grow arm (treatment) |
| compared with | `82dc` (fixed) |
| status | stopped as stalled at step 600 of 1500 |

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

## 2. Methods

| arm | run | grow | start | triangles | steps | warm start | seed | outcome |
|---|---|---|---|---|--:|---|---|---|
| grow | `1118` | 1 | prism, 8 triangles | grows to ≤ 512 | 1500 | fresh | 0x1118 | stalled at 600 |
| fixed | `82dc` | 0 | prism subdivided ×3 | 512 throughout | 1500 | fresh | 0x82dc | stalled at 575 |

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

**Stall rule, and what it stopped.** The experiment's own: solved mark 0.9, i.e. fit error 0.1.
- `1118` (grow) at step 600: best score 0.880 over the last 300 steps vs 0.869 before; it needed +0.02.
- `82dc` (fixed) at step 575: 0.849 vs 0.838.
- **Neither is evaluated, so the preregistered primary (held-out fit error, 256 starts) has no numbers.**

**Deviations from plan.md.** None in the procedure. The analysis below uses the training curves instead of the
held-out evaluation, because the rule left no evaluated arm.

## 3. Results

**Training held-out set only** (32 starts, seed 4242, 56 ticks): not the preregistered metric.

| | grow `1118` | fixed `82dc` |
|---|--:|--:|
| best fit error (radii) | **0.120** (step 525) | 0.151 (step 550) |
| shaped (fit < 0.1) at best | 0 / 32 | 0 / 32 |
| triangles at best | 512 | 512 |
| first step with fit ≤ 0.3 | 50 | 100 |
| first step with fit ≤ 0.2 | 100 | 175 |
| first step with fit ≤ 0.15 | 200 | never |
| stopped as stalled at | 600 | 575 |

Fit error by step:

| step | grow | fixed |
|--:|--:|--:|
| 50 | 0.267 | 0.335 |
| 100 | 0.191 | 0.214 |
| 200 | 0.147 | 0.178 |
| 300 | 0.131 | 0.163 |
| 400 | 0.132 | 0.159 |
| 500 | 0.122 | 0.153 |
| 550 | 0.121 | 0.151 |

References: the prism starts at 1.16 (grow) / 1.18 (fixed); the best any 512-triangle mesh reaches is 0.086.

## 4. Discussion

**Primary.** Untestable: no arm was evaluated.

**On the training curves, the result is consistent with H₁ but doesn't establish it.**
- The growing mesh is ahead at every check: 0.267 against 0.335 at step 50, 0.191 against 0.214 at 100, 0.131
  against 0.163 at 300.
- It plateaus lower: 0.120 against 0.151, which is 21% lower, past the preregistered 10% margin. The fixed mesh
  never reached 0.15; the growing one did by step 200.
- But these are 32 training-set starts, one seed per arm, and not the held-out test. Training-seed variance
  alone could produce a gap this size.

**Mechanism, if the gap is real.** Growth by splitting places cells where the mesh is stretched, and the
rule decides where it pulls. The fixed mesh's cells are spread as the subdivided prism spreads them:
- its prism cap triangles and side triangles have very different sizes;
- once it is stretched onto the cylinder, its cells are uneven, and the vertex-based coverage error punishes
  uneven cells.
- The growing mesh's cells are split to edge lengths of 1–2 wherever they are needed, which spreads them more
  evenly over the surface.

**Why both plateaued above 0.1.**
- The shaped mark sits close to the 512-triangle limit, 0.086, which itself needs cells laid out evenly.
- Both meshes stayed spiky. The fit measures distance to cells, not to the triangles' surfaces, so a spike costs
  little and nothing rewards smoothness.
- The stall rule's 0.02-per-300-steps threshold stopped both while they were still improving slowly (grow
  0.131 → 0.120 over steps 300–525).

**Limitations.**
- One seed per arm.
- No held-out evaluation.
- Starting density and shape regularity differ between arms as well as growth.
- The fit ignores the triangles' surfaces.
- The split length (2.0) and budget (512) were fixed without tuning.

## 5. Conclusion and next experiment

A closed prism that grows only by splitting the edges it stretches does learn to become a capped cylinder: 0.120
radii from it at 512 triangles, near the best such a mesh can do (0.086). On the training curves it did better
than the same rule on a mesh with all its triangles from the start. Neither run reached the test, so this is a
hint, not a finding.

**Next:** rerun both arms with the stall rule relaxed, and with a fit that measures distance to the mesh's
surface (point to triangle) rather than to its cells. Two seeds each would let the held-out test decide H₁, and
spikes would then cost what they should.
