# Option A — specification (thesis-aligned role)

**Canonical:** [../THESIS_SPEC.md](../THESIS_SPEC.md)

## Role

**Secondary:** map \(\theta \in [-2,2]^4\) for media that may admit a computational phase in \((G,\kappa)\). **Not** sufficient to establish the thesis without Protocols A–D on selected \(\theta\).

## Procedure (screening sweep)

- Latin hypercube, 5000 samples, `scipy.stats.qmc.LatinHypercube`
- Per \(\theta\): evaluate \((G=1,\kappa=0.05)\) vs \((G=0,\kappa=0)\) — **screening** \(\Delta R\) only
- Candidates: \(\Delta R > \tau\) → run **thesis_experiment** (NESS + four arms + manifold)

## Full sweep (legacy, unchanged implementation)

- `T_burn=1000`, `T_measure=2000`
- Parallel: `joblib.Parallel(n_jobs=-1)`
- Outputs: `results/sweep_results.pkl`, `.csv`, controls, figures

## Thesis falsification use

If **no** \(\theta\) passes NESS sub-computational check **and** shows arm-4 interaction on the manifold, report **no_transition** in \(\theta\)-space (strong negative result).
