# Substrate experiment specification (thesis-aligned)

## Thesis

Nonlinear coupling applied to a **known non-equilibrium steady state (NESS)** causes a **computational phase transition** — transforming a system that is **demonstrably sub-computational** in its base dissipative state into one that exhibits **non-trivial information processing** — where **neither the gradient alone nor the coupling alone** is sufficient, but **their interaction is both necessary and sufficient**. The location of this transition in **coupling parameter space** defines a **manifold** whose geometry reveals the conditions under which dissipative structures become computational, suggesting that computation is **not** a property of matter at equilibrium but a **phase** that certain driven systems can be **coupled into**.

---

## Design principle

| Layer | Role |
|-------|------|
| **Material parameters** \(\theta = \{a,b,c,d\}\) | Choose the dissipative medium (reaction–diffusion kinetics) |
| **NESS** \((G=0,\kappa=0)\) | Certified base state; must be **sub-computational** before any drive |
| **Gradient geometry** \(G\) | Amplitude of structured field \(T_{x,y} = G \cdot x/(N-1)\) |
| **Coupling strength** \(\kappa\) | Injection \(\kappa \cdot T\) into \(u\)-dynamics (implementation: `alpha` in code) |
| **Interaction** \((G,\kappa)\) both \(>0\) | Only arm predicted to cross the computational threshold |

**CMA-ES / Latin hypercube are prospecting tools** for \(\theta\). The **primary experiment** is the **phase diagram** \(\Phi(G,\kappa)\) and the **four-arm necessity table** at fixed \(\theta\), starting from a **reloaded NESS**.

---

## Default material — Gray-Scott spot NESS

**Pearson (1993) spot parameterization:**

\[
F = 0.035,\quad k = 0.065,\quad D_u = 0.16,\quad D_v = 0.08
\]

\[
\partial_t u = D_u \nabla^2 u - uv^2 + F(1-u) + \kappa\, T
\]
\[
\partial_t v = D_v \nabla^2 v + uv^2 - (F+k)v
\]

- Init: \(u \approx 1\), \(v \approx 0\) + small noise (spot nucleation)
- NESS: self-replicating spots; spatial structure present but **information metrics** \(\Phi_{\mathrm{NESS}} < \Phi_c\) required for thesis eligibility
- Burn: `T_burn=8000` (spot formation), measure `T_measure=2000`
- Periodic boundaries (Laplacian via `numpy.roll`); no edge pinning in Gray-Scott mode
- **Code:** `python main.py` (default `--model gray_scott`)

Legacy **custom** \(\theta=\{a,b,c,d\}\): `--model custom --theta ...`

## Coupling field (unchanged)

- \(T_{x,y} = G \cdot x/(N-1)\); injection \(\kappa \cdot T\) (`alpha` in code)

---

## Operational definitions

| Symbol | Definition |
|--------|------------|
| **NESS** | State after `T_burn` at \(G=0,\kappa=0\); \(\bar\delta < 10^{-4}\) for 100 consecutive steps ⇒ `fixed_point`; else classified as usual |
| **Sub-computational** | \(\Phi_{\mathrm{NESS}} < \Phi_c\) with \(\Phi_c \equiv \tau = 0.05\) (default: \(R\) from metrics below) |
| **Computational phase** | \(\Phi \geq \Phi_c\) with non-trivial attractor (`periodic` or `aperiodic`) |
| **Order parameter** \(\Phi\) | Default **\(R\)**; report also \(\overline{TE}\), \(\overline{AIS}\), \(\lambda\), \(SC\) |
| **\(\Delta\Phi\)** | \(\Phi(G,\kappa) - \Phi_{\mathrm{NESS}}\) |
| **Transition** | Sharp rise of \(\Phi(\kappa)\) at fixed \(G\) past \(\kappa^\*\), or boundary \(\Phi=\Phi_c\) in \((G,\kappa)\) plane |
| **Manifold** | \(\mathcal{M} = \{(G,\kappa) : \Phi(G,\kappa) = \Phi_c\}\) at fixed \(\theta\); estimate via grid or LHS |

### Reward (information metrics)

Per run after `T_measure`:

\[
R = \overline{TE} + \overline{AIS} - 0.5|\lambda| + 0.3 \cdot SC \cdot \mathbb{1}[0.2 < SC < 0.95]
\]

Metrics: `metrics.py` (interior cells, \(k=8\) bins, shuffle correction for TE/AIS).

---

## Protocol A — NESS certificate (required before any transition claim)

1. Fix \(\theta\).
2. Run `Substrate(theta, G=0, alpha=0)` → burn `T_burn=1000`, measure `T_measure=2000`.
3. **Record:** \(\Phi_{\mathrm{NESS}}\), attractor type, \(\bar u\) field, all metrics.
4. **Requirement:** \(\Phi_{\mathrm{NESS}} < \tau\). If not, this \(\theta\) is **ineligible** for the thesis experiment (intrinsically computational).

**Save** `u, v` checkpoint as `ness_state.npz`.

---

## Protocol B — Four-arm necessity / sufficiency (same \(\theta\), same NESS reload)

Reload `(u,v)` from Protocol A for every arm.

| Arm | \(G\) | \(\kappa\) | Field \(T\) | Thesis prediction |
|-----|-------|------------|-------------|-------------------|
| **1 — NESS** | 0 | 0 | \(T=0\) | \(\Phi < \Phi_c\) |
| **2 — Gradient only** | \(G>0\) | 0 | structured | \(\Phi < \Phi_c\) |
| **3 — Coupling only** | 0 | \(\kappa>0\) | **no spatial structure**† | \(\Phi < \Phi_c\) |
| **4 — Interaction** | \(G>0\) | \(\kappa>0\) | structured | \(\Phi \geq \Phi_c\) |

† **Coupling only:** \(\kappa \cdot \tilde T\) with \(\tilde T\) **uniform** or **random** (same mean as structured \(T\)), not \(G\cdot x/(N-1)\). Distinguishes “energy injection” from “gradient geometry.”

**Necessity:** \(\Phi\) low in arms 1–3.  
**Sufficiency:** \(\Phi\) high in arm 4.  
**Interaction:** arm 4 minus max(arms 1–3) \(> \tau_\Delta\) (default \(\tau_\Delta = 0.05\)).

---

## Protocol C — Coupling manifold (primary result)

At eligible \(\theta\), reload NESS for each grid point.

**2D grid (default):**

- \(G \in \{0, 0.1, 0.2, \ldots, 1.0, 1.25, 1.5, 1.75, 2.0\}\)
- \(\kappa \in \{0, 0.05, 0.1, \ldots, 1.0\}\) (step 0.05; adjust as needed)

**Outputs:**

- Heatmap \(\Phi(G,\kappa)\)
- Contour \(\Phi = \Phi_c\) → estimate \(\mathcal{M}\)
- \(\kappa^\*(G)\): smallest \(\kappa\) with \(\Phi \geq \Phi_c\) at fixed \(G\)
- Optional: \(\lambda\) vs \(\kappa\) near \(\kappa^\*\) (criticality proxy)

**Parallelization:** `joblib.Parallel(n_jobs=-1)` over grid points.

---

## Protocol D — Controls (at \((\theta^\*, G^\*, \kappa^\*)\))

Reload NESS; run on interaction point or along manifold:

| Control | \(G\) | \(\kappa\) | \(T\) | Purpose |
|---------|-------|------------|-------|---------|
| Baseline | 0 | 0 | 0 | Sub-computational reference |
| Reversed gradient | \(-G^\*\) | \(\kappa^\*\) | \(-G\cdot x/(N-1)\) | Directionality |
| Decoupled | \(G^\*\) | 0 | structured | Gradient geometry without injection |
| Half gradient | \(G^\*/2\) | \(\kappa^\*\) | — | Threshold |
| Random gradient | \(G^\*\) | \(\kappa^\*\) | random field, matched mean | Spatial structure |

**Pass:** interaction high; controls fail per thresholds in `controls.py`.

---

## Scientific verdict labels

| Label | Criteria |
|-------|----------|
| **`phase_transition`** | NESS sub-computational; arms 1–3 fail; arm 4 passes; \(\exists\,\kappa^\*\); controls pass |
| **`substrate_intrinsic`** | \(\Phi_{\mathrm{NESS}} \geq \Phi_c\) or arm 1–3 high |
| **`interaction_unstable`** | Arm 4 high but controls fail |
| **`no_transition`** | All \(\Phi(G,\kappa) < \Phi_c\) on grid |

Option B legacy label `computation_source` maps as:

- `gradient_driven` → `phase_transition` (pending manifold + arms)
- `substrate_intrinsic` → `substrate_intrinsic`
- `ambiguous` → `interaction_unstable`

---

## Repository layout

```
substrate/
├── THESIS_SPEC.md          # This file (canonical)
├── README.md
├── thesis_experiment/      # Protocols A–D (primary)
│   ├── main.py
│   ├── ness.py
│   ├── arms.py
│   ├── manifold.py
│   ├── controls.py
│   ├── substrate.py        # shared dynamics
│   ├── metrics.py
│   ├── reward.py
│   └── results/
├── option_a/               # Legacy: θ-space map via LHS (supports Protocol C over θ)
└── option_b/               # Legacy: CMA-ES prospecting for θ
```

---

## Option A (revised role) — \(\theta\)-space map

**Not** the primary thesis test. **Use** when:

- Searching whether **any** medium admits a \(\Phi \geq \Phi_c\) region in \((G,\kappa)\).
- Latin hypercube: \(\theta \in [-2,2]^4\), 5000 points.
- Per \(\theta\): quick NESS check + \(\Delta R\) at \((G=1,\kappa=0.05)\) vs \((0,0)\) as **screen** only.
- Full Protocol C only for \(\theta\) with NESS sub-computational and \(\Delta\Phi > \tau_\Delta\).

---

## Option B (revised role) — \(\theta\) prospecting

CMA-ES finds \(\theta\) where **arm 4** score is high **subject to** \(\Phi_{\mathrm{NESS}} < \tau\).

**Objective (revised):**

\[
\min_{\theta}\; -\Delta\Phi \quad \text{s.t.}\quad \Phi_{\mathrm{NESS}} < \tau,\;\; \Phi_{\mathrm{arm2}} < \tau,\;\; \Phi_{\mathrm{arm3}} < \tau
\]

Penalty form:

\[
\mathcal{L} = -\Delta R + \lambda_1 \max(0, \Phi_{\mathrm{NESS}}-\tau) + \lambda_2 \max(0, \Phi_{\mathrm{arm2}}-\tau) + \lambda_3 \max(0, \Phi_{\mathrm{arm3}}-\tau)
\]

with \(\lambda_i \gg 1\). **Do not** optimize raw \(\Delta R\) alone.

After \(\theta^\*\): run Protocols B–D; assign `phase_transition` or falsify.

---

## Figures (thesis paper)

1. NESS: \(\bar u\), \(\Phi_{\mathrm{NESS}}\), attractor  
2. Four-arm bar chart (\(\Phi\))  
3. \(\Phi(G,\kappa)\) heatmap + contour \(\Phi=\Phi_c\)  
4. \(\Phi(\kappa)\) slices at fixed \(G\)  
5. \(\lambda\) vs \(\kappa\) near \(\kappa^\*\)  
6. Control heatmap at \((G^\*,\kappa^\*)\)

---

## Comparison: old vs thesis spec

| Property | Old Option A/B | Thesis-aligned |
|----------|----------------|----------------|
| Primary axis | \(\theta\) only | \((G,\kappa)\) at certified NESS |
| Initial state | Random each eval | **Reload NESS** |
| Success | \(\Delta R > 0.05\) | Arms 1–3 low, arm 4 high + manifold |
| Gradient vs coupling | \(G=0\) vs \(G=1\) | Four arms + decoupled / coupling-only |
| Computation | “Reward gap” | **Phase** in coupling space |

---

## Recommended execution order

1. **`thesis_experiment/`** on candidate \(\theta\) (from literature or mid-CMA run).  
2. **Option A** if no \(\theta\) shows a transition — map falsification.  
3. **Option B** with revised \(\mathcal{L}\) only to **discover** \(\theta\), then (1) again.
