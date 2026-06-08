# Option B — specification (thesis-aligned role)

**Canonical:** [../THESIS_SPEC.md](../THESIS_SPEC.md)

## Role

**Prospecting:** search \(\theta\) where a **phase boundary** may exist. Final claim requires **thesis_experiment** on \(\theta^\*\) (NESS reload, four arms, \(\Phi(G,\kappa)\) grid).

## Revised objective (spec; implement in `optimizer.py`)

Do **not** maximize raw \(\Delta R\) alone.

\[
\mathcal{L}(\theta) = -\Delta R + \lambda_1 \max(0, \Phi_{\mathrm{NESS}}-\tau) + \lambda_2 \max(0, \Phi_{\mathrm{arm2}}-\tau) + \lambda_3 \max(0, \Phi_{\mathrm{arm3}}-\tau)
\]

Default \(\tau=0.05\), \(\lambda_i = 10\).

Arms: NESS \((G=0,\kappa=0)\); gradient-only \((G=1,\kappa=0)\); coupling-only \((G=0,\kappa>0\), uniform \(T\)) — see thesis spec.

## Current implementation (legacy)

- CMA-ES minimizes \(-\Delta R\) only
- 5 runs, `popsize=20`, `maxiter=200`
- Inspect gens 0–29: `inspect_generations.py`

## Post-run (required for thesis)

1. \(\theta^\*\) from best penalized \(\mathcal{L}\) (or legacy best \(\Delta R\) with caution)
2. Run **thesis_experiment** Protocols A–D
3. Label: `phase_transition` | `substrate_intrinsic` | `interaction_unstable` | `no_transition`

## `computation_source` (legacy mapping)

| Legacy | Thesis label |
|--------|----------------|
| `gradient_driven` | `phase_transition` (if manifold + arms confirm) |
| `substrate_intrinsic` | `substrate_intrinsic` |
| `ambiguous` | `interaction_unstable` |
