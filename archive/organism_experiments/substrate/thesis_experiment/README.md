# Thesis experiment (Protocols A–D)

Implements [../THESIS_SPEC.md](../THESIS_SPEC.md).

## Status

Implemented: Protocols A–D, figures, verdict labels.

## Run

### Evolve coupling κ only (recommended first)

Fixed Gray-Scott NESS + fixed **G**; CMA-ES searches **κ** only (no manifold grid).

```bash
cd substrate/thesis_experiment
pip install -r requirements.txt cma
python evolve_coupling.py
python plot_kappa_evolution.py   # optional figure
```

### Full thesis protocols (includes Φ(G, κ) manifold)

```bash
python main.py
python main.py --skip-manifold   # skip Protocol C grid
```

Legacy custom \(\theta\):

```bash
python main.py --model custom --theta 0.5 -0.5 0.3 -0.3
```

Full run includes parallel `Φ(G, κ)` grid per [../THESIS_SPEC.md](../THESIS_SPEC.md).
