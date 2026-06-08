# Spec: `main.py --sweep`

## Purpose

Run a fixed evolved CNN across a 2D grid of thermodynamic parameter combinations,
compute morphological measures at steady state for each combination, and write
results to CSV for heatmap plotting.

---

## CLI Interface

```
python main.py --sweep \
  --model PATH            # path to saved .pt checkpoint (required)
  --ticks INT             # ticks per run (default: 500)
  --decay FLOATS          # space-separated list, e.g. 0.001 0.002 0.003 0.005 0.008
  --repro FLOATS          # space-separated list, e.g. 0.05 0.10 0.15 0.20 0.30
  --repeats INT           # runs per (decay, repro) pair for variance (default: 3)
  --out PATH              # output CSV path (default: data/sweep_results.csv)
  --steady-window INT     # ticks at end over which to average metrics (default: 50)
```

Default decay values:  `[0.001, 0.002, 0.003, 0.005, 0.008]`
Default repro values:  `[0.05, 0.10, 0.15, 0.20, 0.30]`

---

## What One Run Does

For each `(decay, repro)` pair, repeated `--repeats` times:

1. Load CNN from `--model`. Do not mutate or retrain.
2. Override `ENERGY_DECAY = decay` and `REPRODUCTION_THRESHOLD = repro` in config.
   All other parameters stay at their training-time defaults.
3. Run simulation for `--ticks` ticks from a single seed cell.
4. Compute morphological measures over the final `--steady-window` ticks (averaged).
5. Record one row per run in the output CSV.

Early-stop if cell count reaches 0 before `--ticks` — record as extinction
(LCF=0, components=0, cells=0, terrain_depleted=terrain_initial).

---

## Morphological Measures

All measures are computed on the binary alive/dead grid (topology matrix).
Average over the final `--steady-window` ticks.

### Primary: Largest Component Fraction (LCF)
```
LCF = size_of_largest_connected_component / total_alive_cells
```
- Use `scipy.ndimage.label` on the topology matrix with 4-connectivity.
- Returns a value in [0, 1].
- 1.0 = single unified colony (blob). Low = many separated sub-organisms (tiled).
- Set to 0.0 on extinction.

### Secondary: Connected Component Count (CCC)
```
CCC = number of distinct connected components (scipy.ndimage.label)
```
- 1 = single blob. High = tiled colony.
- Set to 0 on extinction.

### Tertiary: Terrain Depletion Fraction (TDF)
```
TDF = (terrain_initial - terrain_remaining) / terrain_initial
```
- Derived from the simulation's existing terrain tracking.
- 1.0 = terrain fully exhausted. Low = organism stabilised before depleting terrain.
- `terrain_initial` = sum of terrain at tick 0.

### Supplementary (log but don't make primary figures)
- `cells_steady`: mean alive cell count over steady window
- `destroyed_energy_final`: total destroyed_energy at final tick (dissipation proxy)
- `organism_energy_steady`: mean sum(energy_matrix) over steady window

---

## Output CSV Schema

```
decay, repro, repeat, ticks_run, cells_steady, lcf, ccc, tdf,
destroyed_energy_final, organism_energy_steady, extinct
```

One row per individual run. Caller aggregates (mean ± std) across repeats for plotting.

---

## Implementation Notes

### Connectivity computation
```python
from scipy.ndimage import label

def morphological_measures(topology: np.ndarray) -> dict:
    """topology: (H, W) bool/int array, 1=alive 0=dead"""
    labeled, n_components = label(topology)
    if n_components == 0:
        return {"lcf": 0.0, "ccc": 0, "cells": 0}
    sizes = np.bincount(labeled.ravel())[1:]  # exclude background label 0
    lcf = sizes.max() / sizes.sum()
    return {"lcf": lcf, "ccc": n_components, "cells": sizes.sum()}
```

### Steady-state averaging
Collect topology snapshots at every tick in the final `--steady-window` ticks.
Average `lcf`, `ccc`, and `cells` across those snapshots before writing the row.
For `tdf`, use terrain values at tick 0 and the final tick only.

### Parallelism
Reuse the existing `multiprocessing.Pool` infrastructure from `CNNEvaluator`.
Each worker receives: `(cpu_state_dict, decay, repro, ticks, steady_window, repeat_seed)`.
Worker returns the full metrics dict for one run.

### Config override
Workers must accept `decay` and `repro` as explicit arguments and pass them
into `Simulation.__init__` (or equivalent config injection), not read from the
global config module, so parallel workers with different parameter combinations
don't clobber each other.

### Seeding
Use `repeat_seed = repeat_index` to set `torch.manual_seed` and `np.random.seed`
at the start of each worker. This makes runs reproducible and variance meaningful.

---

## Suggested Plotting Script (separate file: `plot_sweep.py`)

Reads `data/sweep_results.csv`, aggregates mean across repeats, and produces
three heatmaps side by side:

- **Left:** mean LCF — colormap `viridis`, label "Largest Component Fraction"
- **Centre:** mean CCC — colormap `plasma`, label "Connected Component Count"  
- **Right:** mean TDF — colormap `cividis`, label "Terrain Depletion Fraction"

x-axis: REPRODUCTION_THRESHOLD values
y-axis: ENERGY_DECAY values
Annotate each cell with the mean value rounded to 2 decimal places.
Mark your two existing runs as white stars on all three heatmaps.

```python
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("data/sweep_results.csv")
agg = df.groupby(["decay", "repro"])[["lcf", "ccc", "tdf"]].mean().reset_index()

decay_vals = sorted(agg["decay"].unique())
repro_vals = sorted(agg["repro"].unique())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
measures = [("lcf", "Largest Component Fraction", "viridis"),
            ("ccc", "Connected Component Count",  "plasma"),
            ("tdf", "Terrain Depletion Fraction", "cividis")]

for ax, (col, title, cmap) in zip(axes, measures):
    grid = agg.pivot(index="decay", columns="repro", values=col)
    im = ax.imshow(grid.values, cmap=cmap, origin="lower", aspect="auto")
    ax.set_xticks(range(len(repro_vals))); ax.set_xticklabels(repro_vals, rotation=45)
    ax.set_yticks(range(len(decay_vals))); ax.set_yticklabels(decay_vals)
    ax.set_xlabel("Reproduction Threshold"); ax.set_ylabel("Energy Decay")
    ax.set_title(title)
    plt.colorbar(im, ax=ax)
    for i, d in enumerate(decay_vals):
        for j, r in enumerate(repro_vals):
            val = grid.loc[d, r]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color="white")
    # Mark existing runs
    for (ed, rt) in [(0.002, 0.20), (0.005, 0.05)]:
        if ed in decay_vals and rt in repro_vals:
            xi, yi = repro_vals.index(rt), decay_vals.index(ed)
            ax.plot(xi, yi, "w*", markersize=12)

plt.tight_layout()
plt.savefig("data/sweep_heatmaps.png", dpi=150)
```

---

## What to Expect

Based on your two existing runs:

| Region | Expected LCF | Expected CCC | Expected TDF |
|--------|-------------|--------------|--------------|
| Low decay + high repro (Run 1 corner) | ~0.01 | ~40–80 | ~0.99 |
| High decay + low repro (Run 2 corner) | ~1.0 | ~1 | ~0.2–0.4 |
| Transition band | 0.3–0.7 | 2–20 | varies |

A sharp transition in LCF across the diagonal of the grid is the phase boundary.
If it's sharp (changes within one step), that's a first-order-like transition.
If it's gradual, it's a continuous crossover — still publishable, just described differently.