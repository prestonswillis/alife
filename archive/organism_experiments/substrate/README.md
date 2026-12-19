# Substrate experiments

**Canonical specification:** [THESIS_SPEC.md](THESIS_SPEC.md)

## Thesis (summary)

Nonlinear coupling on a **known NESS** produces a **computational phase transition**: the base state is **sub-computational**; **neither gradient alone nor coupling alone** suffices; **interaction** \((G,\kappa)\) is **necessary and sufficient**. The transition boundary in \((G,\kappa)\) is the **manifold** to measure.

## Primary experiment

**`thesis_experiment/`** — Protocols A–D (NESS → four arms → \(\Phi(G,\kappa)\) manifold → controls).

```bash
cd substrate/thesis_experiment
pip install -r requirements.txt
python evolve_coupling.py   # evolve κ only (no manifold)
# python main.py            # full protocols + Φ(G,κ) grid when ready
```

## Legacy prospecting tools

| Path | Role per thesis spec |
|------|----------------------|
| **`option_a/`** | \(\theta\)-space screen (LHS); full manifold only on promising \(\theta\) |
| **`option_b/`** | CMA-ES to find \(\theta\); **should use penalized objective** (see spec); then run thesis protocols on \(\theta^\*\) |

### Option A

```bash
cd substrate/option_a
pip install -r requirements.txt
python main.py
```

### Option B

```bash
cd substrate/option_b
pip install -r requirements.txt
python main.py
python inspect_generations.py --run 0 --gen-end 29
```

### Inspect CMA-ES (Option B)

Per-generation logs: max \(\Delta R\), top-5 \(R(G{=}0)\), attractor types. See [THESIS_SPEC.md](THESIS_SPEC.md) for how to interpret vs **\(R(G{=}0)<\tau\)** on reloaded NESS.
