# Spec: `main.py --ablate` — Full Ablation Plan

## Purpose

Replace `--sweep` with a structured multi-phase ablation that answers the core thesis question:

> **Do different thermodynamic regimes select for qualitatively distinct evolved strategies, and is the transition between them sharp?**

The sweep showed that `ENERGY_DECAY` has no effect on runtime morphology for a single trained network. The only axis that matters is `REPRODUCTION_THRESHOLD`. The ablation is designed around that finding.

---

## CLI Interface

```
python main.py --ablate \
  --phase INT          # which phase to run (1–4)
  --repro FLOATS       # repro values (default depends on phase)
  --decay FLOATS       # decay values (default: [0.005])
  --repeats INT        # eval runs per point (default: 3)
  --ticks INT          # ticks per eval run (default: 600)
  --steady-window INT  # ticks at end to average over (default: 100)
  --train-epochs INT   # epochs per training run (default: CNN_TRAINING_EPOCHS)
  --train-max-time INT # max ticks per fitness eval during training (default: CNN_TRAINING_MAX_TIME)
  --out PATH           # output CSV (default: data/ablation_phaseN.csv)
  --models-dir PATH    # directory to load/save trained models (default: data/ablation_models/)
```

All phases write to CSV and print per-run progress. Phases 2–4 load trained models produced by Phase 1 — run Phase 1 first.

---

## Output CSV Schema (all phases)

```
phase, train_repro, train_decay, model_path,
eval_repro, eval_decay, repeat,
ticks_run, cells_steady, lcf, ccc, tdf,
destroyed_energy_final, organism_energy_steady, extinct
```

One row per individual eval run. `train_repro` / `train_decay` identify which network was used.

---

## Phase 1 — Train one network per repro value, evaluate at training conditions

**Question:** What morphology does each training regime select for?

**Procedure:**

1. For each `train_repro` in `--repro`:
   - Set `REPRODUCTION_THRESHOLD = train_repro`, `ENERGY_DECAY = --decay[0]` (single decay value).
   - Train a fresh network for `--train-epochs` generations.
   - Save best model to `data/ablation_models/repro{train_repro}.pt`.
   - Evaluate the trained network at its own training conditions for `--repeats` runs.
   - Record morphological measures (LCF, CCC, TDF, cells) averaged over `--steady-window`.

**Default repro values:** `[0.03, 0.05, 0.07, 0.10, 0.13, 0.15, 0.20]`

**Output:** `data/ablation_phase1.csv`

**What to look for:** A table of `train_repro → (LCF, CCC, cells)` showing how each training regime's best strategy looks at steady state. This is the baseline — the identity diagonal of the transfer matrix in Phase 2.

---

## Phase 2 — Cross-evaluation transfer matrix

**Question:** Are the evolved strategies truly distinct attractors, or does a blob network become tiled when evaluated at high repro?

**Procedure:**

1. Load all models trained in Phase 1.
2. For each trained model (indexed by `train_repro`):
   - Evaluate at **every** `eval_repro` in `--repro` for `--repeats` runs each.
   - Record morphological measures per run.

This produces an `N × N` matrix: rows = training repro, columns = eval repro, cells = mean LCF.

**Output:** `data/ablation_phase2.csv`

**What to look for:**
- **Diagonal dominance:** Each network performs best (highest cells, most coherent morphology) at its own training repro.
- **Off-diagonal collapse:** Networks evaluated far from their training repro go extinct or fragment — strategy is not transferable.
- **Asymmetry:** A blob network at low eval repro might stay a blob (robust), while a tiled network at low eval repro might consolidate (fragile). Or vice versa.

A sharp off-diagonal drop in LCF indicates the strategies are genuinely distinct. A gradual off-diagonal degradation indicates a continuum.

---

## Phase 3 — Transition boundary sharpness

**Question:** Is there a sharp boundary in training repro space where the evolved strategy switches from tiled to blob — or is it a gradual crossover?

**Procedure:**

1. Using Phase 1 models, plot `train_repro → mean_LCF` (evaluated at training conditions).
2. Identify the repro interval where LCF transitions from < 0.3 (tiled/fragmented) to > 0.8 (blob).
3. Train additional networks at fine-grained repro values within that interval (5–10 points).
4. Evaluate each at its training repro.
5. Fit a logistic curve to `train_repro → LCF` and report the transition midpoint and width.

**Default fine-grained repro values:** determined from Phase 1 output; spec'd at runtime with `--repro`.

**Output:** `data/ablation_phase3.csv`

**What to look for:**
- **Sharp transition (width < 0.02 repro units):** Suggests a first-order-like bifurcation — the evolutionary landscape has two basins and the selection pressure switches which basin is reachable.
- **Gradual crossover (width > 0.05 repro units):** Suggests a continuous deformation of strategy — publishable as a morphogenetic gradient rather than a phase transition.
- The logistic fit midpoint is the transition repro value to report in the thesis.

---

## Phase 4 — Decay sensitivity re-test on trained networks

**Question:** The single-network sweep showed decay has no runtime effect. Is that true for networks trained at different repro values, or is it specific to the one network tested?

**Procedure:**

1. Load all Phase 1 models.
2. For each trained model, evaluate across `--decay` values (holding `eval_repro = train_repro`).
3. Record morphological measures per (train_repro, eval_decay) combination.

**Default decay values:** `[0.001, 0.002, 0.003, 0.005, 0.008, 0.012, 0.020]`

**Output:** `data/ablation_phase4.csv`

**What to look for:**
- If all networks are insensitive to decay across this range: decay can be dropped from the thesis entirely and REPRODUCTION_THRESHOLD is the sole control parameter.
- If networks trained at high repro (blob strategy) show decay sensitivity while tiled networks do not: decay interacts with strategy type, which is itself a finding worth reporting.
- If a decay threshold exists above which any network goes extinct: that's the thermodynamic viability boundary on the decay axis.

---

## Implementation Notes

### Model naming convention

```
data/ablation_models/repro{train_repro}_decay{train_decay}_gen{N}_{fitness}.pt
```

Example: `repro0.05_decay0.005_gen20_9226.pt`

Phase 1 saves one file per training run. Phase 2–4 load from this directory by scanning for files matching `repro{X}_decay{Y}_*.pt` and taking the highest-generation file per (repro, decay) pair.

### Parallelism

- Training (Phase 1, Phase 3) runs sequentially across repro values — each uses the existing multiprocessing pool internally for population evaluation.
- Evaluation (Phases 2–4) fans out across workers exactly as `--sweep` does.

### Resumability

Phase 1 checks `data/ablation_models/` before training — if a model for a given (repro, decay) already exists, skip training and load it. This lets Phase 1 resume after interruption.

---

## Expected Results Summary

| Phase | Key output | Thesis relevance |
|-------|-----------|-----------------|
| 1 | `train_repro → LCF` baseline | Confirms strategies differ across repro |
| 2 | Transfer matrix | Shows strategies are distinct attractors, not a continuum |
| 3 | Transition midpoint + width | Quantifies sharpness — first-order vs. crossover |
| 4 | Decay sensitivity by network type | Determines whether decay belongs in the story |

Phases 1 and 3 together are sufficient for a thesis claim. Phase 2 strengthens it. Phase 4 cleans it up.
