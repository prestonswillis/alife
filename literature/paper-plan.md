# TNCA: Thesis, Paper Outline, and Ablation Plan
### Thermodynamic Neural Cellular Automata — Complete Revised Document
### Grounded in: collaborator_writeup.md, quick-start.html, methodology.md

---

## Critical Empirical Correction

The two observed runs — tiled colony (Run 1) and compact blob (Run 2) — were produced by **two separately evolved networks** trained under different thermodynamic parameters. They do not represent a single network bifurcating under parameter variation. This is stated explicitly in collaborator_writeup.md:

> "The two morphologies reflect different evolved strategies, not the same network under different parameters."

Additionally, the fixed-network sweep result showed that a trained network does **not** pass between morphological regimes under parameter variation — it is behaviorally stable. This is incorporated as evidence in Section 4.4. All prior framing describing a "phase transition" or "same rule, different morphologies" was incorrect.

---

# Part I — The Thesis

## Thesis Statement

We introduce Thermodynamic Neural Cellular Automata (TNCA), a framework in which the thermodynamic training environment acts as a selection pressure that shapes qualitatively distinct evolved colony strategies. Networks evolved under low-decay, high-reproduction-threshold regimes discover space-filling tiled multi-organism strategies that efficiently tile and deplete available terrain; networks evolved under high-decay, low-reproduction-threshold regimes discover compact single-organism strategies that stabilize within a smaller footprint. This thermodynamically-conditioned behavioral diversity emerges from a novel combination of four mechanisms: a two-stage indirect encoding (CPPN → CNN weights) that structures the evolutionary search space; a dissipative thermodynamic substrate in which organisms are sustained as Prigoginian dissipative structures by continuous terrain throughput; birth-time hidden-state inheritance that propagates behavioral phenotype through cell lineages within a single run; and gradient-free genetic optimization of the full simulation as a black-box. We show that each mechanism is causally load-bearing and that the substrate produces meaningfully different evolved strategies under different thermodynamic regimes.

## What the Thesis Claims

**Claim 1 — Thermodynamic regime shapes evolved behavioral strategy.** Different thermodynamic parameter settings during training select for qualitatively distinct colony morphologies. The tiled strategy and the blob strategy are not random variation — they reflect different fitness optima under different resource pressure conditions.

**Claim 2 — The four pillars are each causally necessary.** Removing the CPPN indirection, decoupling harvest from phenotype, disabling inheritance, or changing the fitness function each degrades colony quality or eliminates strategy differentiation in measurable ways.

**Claim 3 — The framework is novel as a combination.** No prior system combines CPPN-generated CNN weights, discrete thermodynamic conservation with a `destroyed_energy` sink, phenotype-coupled terrain harvesting, and birth-time hidden-state inheritance. The literature review establishes this rigorously.

## What the Thesis Does NOT Claim

- That the same trained network produces different morphologies under different evaluation parameters (the sweep result confirmed it does not — this stability is evidence that the strategies are distinct attractors)
- That there is a sharp phase transition boundary in parameter space for a fixed network
- That the two observed morphologies are opposite ends of a continuous spectrum in a single network

---

# Part II — Paper Outline

## Title
**TNCA: Thermodynamic Selection Pressure Shapes Evolved Colony Strategy in Neural Cellular Automata**

## Abstract (draft)

We introduce Thermodynamic Neural Cellular Automata (TNCA), a framework combining four mechanisms absent together from prior work: CPPN-generated CNN weights as a two-stage indirect encoding for CA update rules, a discrete thermodynamic substrate grounding organisms as Prigoginian dissipative structures sustained by terrain throughput, birth-time hidden-state inheritance as a developmental memory mechanism, and gradient-free genetic optimization. We demonstrate that different thermodynamic training environments select for qualitatively distinct evolved colony strategies — networks evolved under low decay discover space-filling tiled multi-organism colonies; networks evolved under high decay discover compact single-organism colonies — and that each of the four mechanisms causally contributes to this behavioral diversity. A training condition sweep over 25 parameter combinations maps the fitness landscape that the thermodynamic substrate creates, showing systematic variation in evolved colony morphology with training regime. TNCA provides a principled substrate for studying how resource constraints shape the evolution of cooperative behavior in artificial life.

---

## Section 1 — Introduction

1.1 **The open problem.** NCA frameworks (Mordvintsev, CA-NEAT, Flow-Lenia) treat organisms as pattern-maintainers, rule-explorers, or physics-embedded entities. None asks: how does thermodynamic resource pressure shape what behavioral strategies evolution discovers? None treats organisms as Prigoginian dissipative structures sustained by continuous throughput from an external source.

1.2 **What TNCA does differently.** The thermodynamic substrate makes survival non-trivial — cells must harvest energy from terrain, share it cooperatively, and resist decay. The GA evolves strategies for doing this. Different thermodynamic conditions make different strategies optimal. The two observed morphologies are evidence of this: one network discovers tiling maximizes coverage under low decay; another discovers compactness stabilizes under high decay pressure.

1.3 **Contributions:**
- TNCA framework formally defined as a 5-tuple (CPPN, CNN, CA grid, thermodynamic substrate, inheritance rule)
- Empirical demonstration that thermodynamic training regime shapes evolved strategy (two qualitatively distinct morphologies from two training conditions; training condition sweep over 25 conditions)
- Ablation evidence that each of the four pillars is causally load-bearing
- Cross-condition transfer experiment showing strategies are distinct attractors, not a continuum
- Open-source implementation

1.4 Paper roadmap.

---

## Section 2 — Background and Related Work

2.1 **Neural Cellular Automata.** Mordvintsev et al. (2020) — gradient-trained pattern growth, no energy, no evolution. Niklasson et al. (2021) — hidden channels not transmitted at birth. PD-NCA (Sakana AI 2025) — in-loop gradient learning, spatial competition not resource competition. HyperNCA (Najarro et al. 2022) — NCA generates network weights (inverse of TNCA's relationship).

2.2 **CPPN Indirect Encoding.** Stanley et al. (2009) HyperNEAT — CPPN maps coordinates to connection weights, topology evolved with NEAT. CA-NEAT (Nichele et al. 2017) — CPPN is the CA rule directly; fixed-target morphogenesis only; no energy substrate.

2.3 **Energy Conservation in CA.** Lenia (Chan 2019) — no energy economy. Flow-Lenia (Plantec et al. 2023) — continuous mass conservation, no external source, no neural rule, no evolution. Daymude et al. (2021) — tree-structured energy propagation, theoretical basis for capacity-constrained sharing.

2.4 **Thermodynamics and Dissipative Structures.** Prigogine (1977) — dissipative structures maintained by energy throughput far from equilibrium. TNCA instantiates this quantitatively with a per-tick conservation identity and auditable `destroyed_energy` sink.

2.5 **Evolving CA Rules.** Mitchell et al. (1993) — GA over discrete CA rule tables; no neural update rule; no energy. TNCA extends to CPPN-generated CNN rules with thermodynamic fitness under varying training conditions.

2.6 **Epigenetic Inheritance.** Vadée-Le-Brun et al. (2015) — epigenetic markers across evolutionary generations. TNCA inheritance operates at the developmental timescale within a single simulation run.

**Gap summary table:**

| Framework | Neural rule | Thermodynamic substrate | CPPN encoding | Birth inheritance | Training regime → strategy |
|-----------|------------|------------------------|---------------|-------------------|--------------------------|
| Mordvintsev NCA | ✓ | ✗ | ✗ | ✗ | ✗ |
| CA-NEAT | ✓ (direct) | ✗ | ✓ | ✗ | ✗ |
| Flow-Lenia | ✗ | ✓ (continuous) | ✗ | ✗ | ✗ |
| PD-NCA | ✓ | ✗ | ✗ | ✗ | ✗ |
| **TNCA** | **✓** | **✓ (discrete)** | **✓ (two-stage)** | **✓** | **✓** |

---

## Section 3 — The TNCA Framework

3.1 **Framework definition.** TNCA = (𝒢, 𝒞, ℰ, ℐ, 𝒜):
- 𝒢 — CPPN: fixed-topology 3-layer MLP mapping `[radial_distance, in_ch_norm, out_ch_norm]` to weight values
- 𝒞 — CNN: two-layer convolutional network whose weights are generated by 𝒢; the shared per-cell update rule
- ℰ — Thermodynamic substrate: terrain, energy matrix, sharing rates, nonlinear decay, conservation identity
- ℐ — Inheritance rule: `S_new = S_off + h_parent × (S_on − S_off)` at birth
- 𝒜 — Genetic algorithm: truncation selection, CPPN weight mutation, fitness = integrated cell count

3.2 **Cell state.** Six variables: alive/dead, energy ∈ [0,1], sharing rate ∈ {S_off, S_on}, hidden channel ∈ {0,1}, orientation ∈ {0, π/4, ..., 7π/4}, parent direction.

3.3 **Tick sequence.** Four phases: (1) harvest and decay, (2) CNN forward pass in local orientation frame, (3) energy sharing with capacity constraints and source removal, (4) birth and terrain update.

3.4 **Thermodynamic conservation.** Full derivation: `sum(energy) + sum(terrain) + sum(pending_birth) + destroyed_energy = const` per tick. Proof that sharing step is energy-neutral. Invariants table.

3.5 **Harvest formula.** `harvest = min(terrain, sharing_rate × HARVEST_RATE)` — behavioral phenotype directly coupled to resource acquisition efficiency. A cell that shares more also harvests more.

3.6 **Decay formula.** `sharing_rate³ × (1 − avg_neighbor_energy)² × ENERGY_DECAY` — nonlinear. The cubic sharing term means high-sharing cells pay superlinearly; the squared density term means isolated cells decay faster than dense colonies. Both terms create nonlinear selection pressure that amplifies thermodynamic differentiation between training regimes.

3.7 **Parent-only income restriction.** Child cells receive energy only from their dominant parent, not from all neighbors. Seed cells receive only their own shareable energy. This creates a directed tree structure for energy flow within a colony, distinct from omnidirectional diffusion.

3.8 **CPPN → CNN weight generation.** Radial coordinate scheme, normalization, generation formula. Distinction from CA-NEAT (CPPN not generating CNN weights) and HyperNEAT (topology not evolved).

3.9 **Inheritance rule.** Parent direction via argmax over inbound energy contributions. Child sharing rate from parent hidden channel. Orientation from anti-parent direction.

3.10 **C₈ orientation equivariance.** Bucket-offset ring permutation. Behavior is a property of the rule, not an artifact of seed orientation.

3.11 **Genetic algorithm.** Population 16, truncation selection, mutation rate 0.01, magnitude 0.05, 100 generations, 100 ticks per evaluation.

---

## Section 4 — Thermodynamic Regime Shapes Evolved Strategy

4.1 **Experimental setup.** Two full training runs under different thermodynamic parameters. Each: 100 GA generations, population 16, 100-tick fitness evaluation. Results evaluated at 500 ticks steady-state.

4.2 **Run 1 — Tiled colony** (ENERGY_DECAY=0.002, REPRODUCTION_THRESHOLD=0.2). Evolved strategy: 4,112 cells in spatially periodic arrangement of ~30–50 cell sub-organisms. Dark energy-sink core, green sharing-on ring per sub-organism. Near-total terrain depletion (55.46 remaining of ~20,768 system energy). High TDF. Under low decay pressure, the GA discovered a space-filling strategy: many small organisms that collectively tile the terrain and extract nearly all available energy.

4.3 **Run 2 — Compact blob** (ENERGY_DECAY=0.005, REPRODUCTION_THRESHOLD=0.05). Evolved strategy: 886 cells in a single elliptical colony. White high-energy core, red low-sharing periphery consistent with the inheritance mechanism (frontier cells born from h=0 parents inherit S_off). Substantial terrain remaining (495 units). Low TDF. Under high decay pressure, the GA discovered a stability-preserving strategy: a single compact organism that stabilizes before exhausting resources.

4.4 **Interpretation.** These are two distinct fitness optima, each optimal under its respective thermodynamic training condition. The fixed-network sweep result — showing that a trained network is behaviorally stable across parameter variation — confirms these are genuinely distinct attractors, not neighboring points on a continuous spectrum. A tiled-strategy network does not become a blob under blob-regime parameters; it simply performs differently. This stability is the correct interpretation of the sweep result and strengthens the claim that the training conditions select for structurally different strategies.

4.5 **The inheritance phenotype signature.** The red periphery of Run 2 is directly predicted by the inheritance mechanism. Frontier cells were born from parents with h=0, inheriting S_off. Interior cells with h=1 produce sharing-on offspring inward. This spatial structure is observable evidence of Pillar 3 operating within a single run.

4.6 **What a systematic sweep reveals.** The training condition sweep (Section 6) maps which (decay, repro_threshold) conditions select for tiled strategies, which for blob strategies, and whether there are intermediate or qualitatively different strategies in between. The 1D sub-sweeps (Section 6.6) isolate the individual contributions of each parameter.

---

## Section 5 — Ablation Study

5.1 **Protocol.** All evaluation ablations use the two baseline CNNs (one per training condition). 500 ticks per run, metrics averaged over final 50-tick steady window. Universal metrics: LCF, CCC, TDF, cells_steady, Moran's I, extinct flag. Full protocol in Appendix A. Key diagnostic: whether the LCF difference between Baseline A (tiled) and Baseline B (blob) is preserved, reduced, or eliminated under each ablation.

5.2 **Pillar 1 — Encoding (A1).** Full CPPN-GA vs. direct GA on raw CNN weights vs. random CPPN vs. random CNN vs. CPPN with full 2D kernel coordinates (not just radial). Run under both thermodynamic conditions. Measure: fitness curves over 100 generations, cells_steady, extinct rate, whether each condition still produces its characteristic morphology.

5.3 **Pillar 2 — Thermodynamics (A3).** Full substrate vs. decoupled harvest vs. no decay vs. leaky energy vs. no terrain depletion vs. linear decay vs. no density term vs. no sharing cost vs. weaker exponents. Applied to both training conditions. Key question: does disrupting the substrate eliminate or reduce the LCF difference between training conditions?

5.4 **Pillar 3 — Inheritance (A2).** Inheritance on vs. fixed-zero vs. random vs. inverted. Dynamic range sweep (ΔS ∈ {0.2, 0.6, 0.9}). Measure: Moran's I, spatial heatmaps of sharing_rate, whether red-periphery structure survives.

5.5 **Pillar 4 — Fitness function (A5).** Integrated count vs. final count vs. peak count vs. survival time. Each trained under both conditions. Key question: does strategy differentiation between conditions persist under alternative fitness functions?

5.6 **Summary table.** Pillar, ablation condition, key metric, result direction, conclusion.

---

## Section 6 — Training Condition Sweep

6.1 **Design.** Train a full GA run under each of 25 (decay, repro_threshold) combinations. 3 seeds per combination. Evaluate best CNN from each seed at 500 ticks.

6.2 **Parameter grid.**
- `ENERGY_DECAY` ∈ {0.001, 0.002, 0.003, 0.005, 0.008}
- `REPRODUCTION_THRESHOLD` ∈ {0.05, 0.10, 0.15, 0.20, 0.30}

6.3 **Analysis.** LCF heatmap across training conditions. Mark Run 1 (0.002, 0.20) and Run 2 (0.005, 0.05) as anchor points. Identify whether LCF varies systematically — low-decay/high-repro producing tiled (low LCF), high-decay/low-repro producing blob (high LCF). If a boundary exists, fit a logistic classifier to define the strategy selection boundary.

6.4 **Terrain generalization.** Replicate the 2D sweep under Perlin terrain and energy-mask terrain. Key question: is strategy differentiation a property of the TNCA framework generally, or specific to sine terrain geometry? If LCF gradient disappears on Perlin terrain, terrain structure is a confound of the thermodynamic claim.

6.5 **Cross-condition transfer.** Evaluate Baseline A (tiled) at Condition B parameters and Baseline B (blob) at Condition A parameters. Report cells_steady, LCF, extinct rate. The fixed-network sweep already showed one direction of this; this experiment closes the loop and formally establishes that each network is specialized to its training regime.

6.6 **1D parameter sub-sweeps.** Fix REPRODUCTION_THRESHOLD at 0.10 (midpoint) and sweep ENERGY_DECAY over 5 values. Fix ENERGY_DECAY at 0.003 (midpoint) and sweep REPRODUCTION_THRESHOLD over 5 values. Report LCF for each. This isolates which parameter is the primary driver of strategy differentiation.

---

## Section 7 — Robustness and Sensitivity

7.1 **GA hyperparameter sensitivity.** Population size ∈ {8, 16, 32}, mutation rate ∈ {0.005, 0.01, 0.02}, mutation magnitude ∈ {0.025, 0.05, 0.10}. Measure: LCF difference between conditions preserved across variants?

7.2 **Grid size.** WORLD_SIZE ∈ {48, 72, 96}. Same characteristic morphologies?

7.3 **Multi-seed initialization.** Train both conditions with 2 and 4 seeds. Does tiled strategy emerge from multi-seed initialization, or is it specific to single-seed colony dynamics?

7.4 **Orientation equivariance at training.** Train both conditions without C₈ equivariance (world-frame CNN). Measure: angular anisotropy of colony shape across replicates; whether LCF differentiation between conditions is preserved. Note: the existing evaluation ablation (A4) tests a fixed network without equivariance; this test establishes whether equivariance affects which strategies the GA discovers.

---

## Section 8 — Discussion

8.1 **What the two morphologies mean.** Genuinely different evolutionary attractors under different selection pressures, not a phase transition. The tiled strategy is optimal when decay is low (energy is cheap to maintain, spreading maximizes coverage). The compact strategy is optimal when decay is high (compactness minimizes loss). The fixed-network stability result confirms they are structurally distinct solutions.

8.2 **r/K selection analogy.** Different thermodynamic selection pressures selecting for different cooperative strategies is analogous to r/K selection theory: resource-rich, low-mortality environments select for r-strategists (many small, broad spread); resource-scarce, high-mortality environments select for K-strategists (fewer, high investment per individual). The tiled strategy is an r-analog; the compact blob is a K-analog.

8.3 **The inheritance signature.** The red-periphery / green-interior structure of Run 2 is the clearest within-paper demonstration that Pillar 3 is functional — it is a spatial pattern directly predicted by the inheritance rule.

8.4 **The decay formula's role.** The nonlinear decay formula (`S³ × (1−Ē)²`) creates superlinear costs for high-sharing strategies and amplified penalties for isolation. Under high decay, this makes any high-sharing strategy energetically prohibitive, driving the GA toward compact low-sharing solutions. Under low decay, these penalties are manageable, allowing space-filling high-sharing strategies to dominate. The decay formula is thus one of the primary mechanisms through which thermodynamic regime shapes strategy — not merely a design detail.

8.5 **The parent-only income restriction's role.** By routing energy in a directed tree rather than allowing omnidirectional flow, the parent-only restriction creates spatial directionality in colony growth — new cells grow outward from the colony boundary rather than forming in arbitrary locations. This is what produces the compact elliptical shape of Run 2 and the outward-tiling geometry of Run 1.

8.6 **Limitations.** Training sweep computationally expensive. Only two training conditions fully characterized at baseline. Single seed initialization in baseline runs; multi-seed behavior unexplored. Terrain type not varied in baseline runs.

8.7 **Future work.** Multi-organism competition between networks evolved under different conditions. Novelty search over the training condition space. Continuous sharing rate. Longer evaluation horizons. Terrain type as an additional training condition axis.

---

## Section 9 — Conclusion

TNCA demonstrates that thermodynamic training conditions act as a selection pressure shaping qualitatively distinct evolved colony strategies. The framework's four pillars — indirect encoding, dissipative substrate, developmental inheritance, gradient-free optimization — are each causally necessary for producing stable, behaviorally coherent colonies. The two observed morphologies (tiled r-analog, compact K-analog) illustrate the behavioral range the substrate supports, and the training condition sweep maps the fitness landscape that creates this range.

---

## Appendices

**Appendix A — Full Ablation Protocol** (Part III of this document)
**Appendix B — Conservation Identity Proof**
**Appendix C — Implementation Details** (CPPN coordinate scheme, CNN architecture, bucket-offset ring permutation)
**Appendix D — Configuration Parameters Table**

---

# Part III — Ablation Procedure Plan

## Design Principles

**Ordered for fail-fast execution.** Each stage has an explicit go/no-go gate. Stop and diagnose if a gate fails before spending compute on later stages.

**Two baselines, not one.** All evaluation ablations use both Baseline A (tiled) and Baseline B (blob). The key diagnostic throughout is whether the LCF difference between them is preserved, reduced, or eliminated under each ablation condition.

**Training ablations vs. evaluation ablations.** Stages 1–4 mostly train new networks under modified conditions. Stage 5 is a pure evaluation ablation (fixed-network sweep, already partially done). Stage 6 is the primary training sweep.

---

## Shared Protocol

### Universal Metrics (every run)

| Metric | Formula | Purpose |
|--------|---------|---------|
| **LCF** | `max_component / total_alive` (4-connectivity, scipy.ndimage.label) | Strategy discriminator: ~0 = tiled, ~1 = blob |
| **CCC** | Count of connected components | Secondary strategy discriminator |
| **TDF** | `(terrain_0 − terrain_T) / terrain_0` | Resource extraction efficiency |
| **cells_steady** | Mean alive cells over final 50 ticks | Colony size at equilibrium |
| **Moran's I** | Spatial autocorrelation of sharing_rate across living cells | Inheritance lineage coherence |
| **extinct** | 1 if cells = 0 before episode end | Failure flag |
| **ΔLCF** | `LCF(Baseline B) − LCF(Baseline A)` per ablation condition | Primary diagnostic: strategy differentiation preserved? |

### Steady-State Protocol
- All evaluation runs: **500 ticks**
- Metrics averaged over **final 50 ticks**
- Extinction: record zeros, set extinct=1, continue

### Baseline CNNs
- **Baseline A:** Trained at ENERGY_DECAY=0.002, REPRODUCTION_THRESHOLD=0.2 → tiled strategy
- **Baseline B:** Trained at ENERGY_DECAY=0.005, REPRODUCTION_THRESHOLD=0.05 → blob strategy
- Used in all evaluation ablations (Stages 1–4, Stage 5)
- Stage 6 trains new networks under each of 25 conditions

### Failure Modes

| Failure | Meaning | Response |
|---------|---------|---------|
| Stage 0: either baseline extinct | System not viable | Retrain; check terrain and seed energy |
| Stage 0: LCF(A) ≈ LCF(B) | Training conditions don't select different strategies | Thesis Claim 1 fails at baseline; stop and diagnose |
| Stage 1: A1b matches A1a | CPPN adds no evolutionary value | Drop Pillar 1; reframe as three-pillar thesis |
| Stage 2: ΔLCF preserved under all A3 variants | Substrate coupling not load-bearing | Soften Pillar 2; thermodynamic parameters shape strategy but coupling mechanism doesn't |
| Stage 3: Moran's I ≈ 0 | Inheritance non-functional | Drop Pillar 3; check CNN hidden channel outputs |
| Stage 6: no LCF gradient | Training regime doesn't shape strategy systematically | Thesis Claim 1 significantly weakened |

---

## Stage 0 — Baseline Characterization
*Run first. Everything else depends on this.*

### Purpose
Establish that Baseline A and Baseline B produce reliably distinct strategies at 500 ticks. Characterize the LCF gap that all subsequent ablations will use as their diagnostic.

### Steps
1. Verify both existing trained networks produce their characteristic morphologies at 500 ticks
2. Run each baseline: 10 seeds, 500 ticks, record all universal metrics
3. Report mean ± std. Required: LCF(A) < 0.3, LCF(B) > 0.7, CCC(A) >> CCC(B), TDF(A) > TDF(B)
4. Compute Moran's I for both baselines — establishes inheritance baseline before ablating it
5. Record ΔLCF as the reference gap for all subsequent stages

### Go / No-Go
- **Go:** LCF(A) < 0.3, LCF(B) > 0.7, both extinct rate < 30%, ΔLCF > 0.4
- **No-Go:** LCF(A) ≈ LCF(B). Training conditions don't select different strategies. Thesis Claim 1 fails immediately. Do not proceed.

**Runs:** 2 baselines × 10 seeds = 20 evaluation runs

---

## Stage 1 — Pillar 1: Encoding Ablation (A1)
*Does the CPPN indirection make evolutionary search better and produce more reliable strategy differentiation?*

### Thesis grounding
Pillar 1 claims the two-stage encoding (CPPN → CNN weights) makes the GA's search space more navigable than alternatives. If A1b (direct GA on raw weights) produces the same strategy differentiation and fitness trajectories, the CPPN adds no value and Pillar 1 must be dropped.

### Conditions

| ID | Description |
|----|-------------|
| **A1a** | Full TNCA — CPPN generates CNN weights, GA over CPPN weights (baseline) |
| **A1b** | Direct GA — GA mutates raw conv1/conv2 weight tensors directly, no CPPN |
| **A1c** | Random CPPN — CPPN present, random weights, no GA |
| **A1d** | Random CNN — no CPPN, no GA, fully random weights |
| **A1e** | Full 2D CPPN — CPPN takes `[x_norm, y_norm, in_ch_norm, out_ch_norm]` instead of radial distance only |

A1e tests whether the radial-only coordinate scheme (which enforces rotational symmetry in generated kernels) is important, or whether arbitrary 2D coordinates produce equivalent results.

### Steps
1. Train A1b under both thermodynamic conditions: 100 generations, population 16, 10 seeds each
2. Train A1e under both conditions: 10 seeds each
3. Evaluate A1b and A1e best CNNs: 500 ticks, 3 replicates per seed
4. Run A1c and A1d: 10 random samples under both conditions, 500 ticks each
5. Plot fitness curves (mean ± std) for A1a vs A1b over 100 generations under both conditions
6. Compare: ΔLCF between conditions for each encoding variant. Does strategy differentiation persist?
7. Compare: cells_steady, extinct rate, fitness curve convergence speed

### Go / No-Go
- **Go:** A1a reaches higher mean fitness than A1b by generation 50 under both conditions, AND ΔLCF is larger under A1a than A1b (encoding helps strategy differentiation, not just fitness)
- **No-Go:** A1b matches A1a in both fitness and ΔLCF. Drop Pillar 1.

**Runs:** A1b: 2 × 10 training + 60 evaluation; A1e: 2 × 10 training + 60 evaluation; A1c/A1d: 2 × 10 evaluation each. Total: ~180 runs

---

## Stage 2 — Pillar 2: Thermodynamic Ablation (A3)
*Is the dissipative substrate load-bearing — does disrupting it reduce or eliminate strategy differentiation?*

### Thesis grounding
Pillar 2 claims the thermodynamic machinery creates the selection pressure that differentiates strategies. The key test is not just whether ablated systems produce stable colonies, but whether they still produce *different* colonies under different training conditions. If ΔLCF collapses under an ablation, that mechanism is causal.

### Conditions

**Substrate architecture ablations:**

| ID | Description |
|----|-------------|
| **A3a** | Full TNCA — baseline |
| **A3b** | Decoupled harvest — `harvest = ENERGY_HARVEST_RATE` (constant, not `min(terrain, S × HARVEST_RATE)`) |
| **A3c** | No decay — `ENERGY_DECAY = 0` |
| **A3d** | Leaky energy — conservation identity disabled; energy silently lost |
| **A3e** | No terrain depletion — terrain never depletes; infinite resource |
| **A3f** | No parent-only restriction — children receive full neighbor sum (like candidates); seed-only restriction also removed |

**Decay formula nonlinearity ablations (all trained under both conditions):**

| ID | Formula | What it isolates |
|----|---------|-----------------|
| **A3g** | `S × η_D` | Removes both nonlinearities; fully linear decay |
| **A3h** | `S³ × η_D` | Removes neighborhood density protection; sharing cost only |
| **A3i** | `(1−Ē)² × η_D` | Removes sharing cost; density protection only |
| **A3j** | `S² × (1−Ē) × η_D` | Weaker nonlinearity; tests whether specific exponents matter |

### Steps
1. Train under each A3 condition at both thermodynamic parameter settings: 10 seeds each
2. Evaluate best CNNs: 500 ticks, 3 replicates
3. Primary metric: ΔLCF between conditions for each A3 variant. Which ablations collapse it?
4. Secondary: cells_steady, TDF, extinct rate per condition
5. For A3f specifically: measure colony shape regularity — does removing parent-only restriction produce less directed growth?
6. For decay ablations (A3g–A3j): plot ΔLCF vs. decay formula variant — which term is most responsible for differentiation?

### Go / No-Go
- **Go:** At least one of A3b, A3e, A3f, or A3g significantly reduces ΔLCF (strategies converge). That ablation is causally implicated in strategy differentiation.
- **No-Go (soft):** ΔLCF preserved under all variants. Substrate decoupling doesn't affect strategy selection. Soften Pillar 2: parameters shape strategy; the specific coupling formulas do not.
- **No-Go (interesting):** A3c (no decay) or A3e (no depletion) produces LARGER ΔLCF. Decay and scarcity are constraining strategy diversity, not creating it. Report and discuss.

**Runs:** A3a–A3f: 6 conditions × 2 training × 10 seeds = 120 training + 360 evaluation; A3g–A3j: 4 conditions × 2 training × 10 seeds = 80 training + 240 evaluation. Total: ~800 runs

*Note: This is the most expensive stage. Run A3b and A3g first as fast checks (20 training runs each) before committing to the full set.*

---

## Stage 3 — Pillar 3: Inheritance Ablation (A2)
*Does birth-time inheritance produce the spatial phenotype structure observed in Run 2?*

### Thesis grounding
The red-periphery / green-interior structure in Run 2 is directly predicted by the inheritance mechanism. This ablation tests whether disabling inheritance destroys that structure (Moran's I drops) and whether the spatial heatmaps lose their peripheral differentiation.

### Conditions

**3a — Mechanism presence (both baselines):**

| ID | Description |
|----|-------------|
| **A2a-on** | Full inheritance — `S_new = S_off + h_parent × ΔS` (baseline) |
| **A2a-zero** | No inheritance — children always init at `S_off = 0.2` |
| **A2a-random** | No inheritance — children get random S in [S_off, S_on] |
| **A2a-inverted** | Inverted — h=1 parent → S_off child; h=0 → S_on child |

**3b — Dynamic range sweep (Baseline B only, where spatial structure is visible):**

| ID | S_off | S_on | ΔS |
|----|-------|------|-----|
| **A2b-narrow** | 0.4 | 0.6 | 0.2 |
| **A2b-default** | 0.2 | 0.8 | 0.6 |
| **A2b-extreme** | 0.05 | 0.95 | 0.9 |

### Steps
1. Evaluate both baselines under A2a conditions: 10 seeds, 500 ticks each (no retraining needed — evaluate existing baselines)
2. Compute Moran's I over steady window per condition
3. Generate spatial heatmaps of sharing_rate at tick 500 for representative seeds — does red periphery disappear under A2a-zero?
4. Two-sample t-test: A2a-on vs. A2a-random Moran's I distribution
5. Run A2b using Baseline B: 3 ΔS values × 10 seeds, record Moran's I
6. Plot Moran's I vs. ΔS — expect monotonic increase if inheritance drives spatial structure

### Go / No-Go
- **Go:** A2a-on Moran's I significantly > A2a-random (p < 0.05). Spatial heatmaps show visible peripheral red structure under A2a-on that disappears under A2a-zero/random.
- **No-Go (soft):** Moran's I indistinguishable across conditions. Inheritance is coded but not producing lineage structure. Diagnostic: check CNN produces non-trivial hidden channel outputs. Soften claim.
- **No-Go (hard):** Drop Pillar 3.

**Runs:** A2a: 4 conditions × 2 baselines × 10 seeds = 80; A2b: 3 conditions × 10 = 30. Total: 110 runs

---

## Stage 4 — Pillar 4: Fitness Function Ablation (A5)
*Does integrated count specifically select for thermodynamically sustainable strategies?*

### Thesis grounding
Pillar 4 claims gradient-free GA with integrated count fitness selects for sustained throughput strategies. If all fitness functions produce the same strategy differentiation, the fitness function shape is irrelevant. If peak-count fitness eliminates differentiation, integrated count is specifically selecting for sustainability.

### Conditions (trained under both thermodynamic conditions)

| ID | Formula | What it selects for |
|----|---------|-------------------|
| **A5a** | `F = Σ|T_t|` — integrated count (baseline) | Persistence over full episode |
| **A5b** | `F = |T_{100}|` — final count | Survival at final tick |
| **A5c** | `F = max_t |T_t|` — peak count | Maximum colony size |
| **A5d** | `F = t_extinction` — survival time | Longevity regardless of size |

### Steps
1. Train under each fitness function at both thermodynamic conditions: 10 seeds each
2. Evaluate: 500 ticks, 3 replicates, all metrics
3. Primary: is ΔLCF preserved, reduced, or eliminated under each fitness function?
4. Secondary: does A5c (peak count) produce boom-bust behavior (high TDF, high extinct rate)?

### Go / No-Go
- **Go:** A5c produces significantly higher extinct rate and higher TDF than A5a under Condition A. ΔLCF is smaller under A5c than A5a (strategies converge when optimizing for peak rather than persistence).
- **No-Go:** All fitness functions preserve ΔLCF. Fitness function shape doesn't matter for strategy differentiation. Note and report.

**Runs:** 3 non-baseline conditions × 2 training × 10 seeds = 60 training; 60 × 3 replicates = 180 evaluation. Total: ~240 runs

---

## Stage 5 — Cross-Condition Transfer and Fixed-Network Evaluation
*Establishes that the two strategies are distinct attractors, not neighboring points on a continuum.*

### Thesis grounding
The fixed-network sweep already showed behavioral stability under parameter variation. This stage formalizes that result and extends it as a bidirectional cross-condition transfer test.

### Steps
1. Evaluate Baseline A (tiled) at Condition B parameters (ENERGY_DECAY=0.005, REPRODUCTION_THRESHOLD=0.05): 10 seeds, 500 ticks
2. Evaluate Baseline B (blob) at Condition A parameters (ENERGY_DECAY=0.002, REPRODUCTION_THRESHOLD=0.20): 10 seeds, 500 ticks
3. Report: cells_steady, LCF, extinct rate for each cross-condition evaluation
4. Compare to same-condition performance from Stage 0
5. Incorporate existing fixed-network sweep results if available

### Expected result
- Baseline A at Condition B: either lower cells_steady than Baseline B at Condition B (tiled strategy performs worse under high-decay parameters), OR similar but with different morphology (tiled structure persists even under high decay). Either result is informative.
- Baseline B at Condition A: similar expectation.

### What this shows
Cross-condition performance gaps confirm the strategies are specialized. If Baseline A performs as well as Baseline B at Condition B parameters, the strategies are interchangeable and the training condition claim weakens significantly.

**Runs:** 2 cross-condition evaluations × 10 seeds = 20 runs

---

## Stage 6 — Training Condition Sweep (Primary Empirical Experiment)
*Maps the fitness landscape the thermodynamic substrate creates.*

### Thesis grounding
This is the central empirical result. A systematic gradient in LCF across 25 training conditions is the primary evidence for Claim 1: that thermodynamic regime shapes evolved strategy systematically, not just at two isolated points.

### Design
- 25 training conditions: 5×5 grid of (ENERGY_DECAY, REPRODUCTION_THRESHOLD)
- ENERGY_DECAY ∈ {0.001, 0.002, 0.003, 0.005, 0.008}
- REPRODUCTION_THRESHOLD ∈ {0.05, 0.10, 0.15, 0.20, 0.30}
- 3 seeds per condition: 75 training runs
- Evaluate each best CNN at 500 ticks, 3 replicates: 225 evaluation runs

### Steps
1. Run 75 training runs (full GA, 100 generations each)
2. Evaluate each best CNN: 500 ticks, 3 replicates, all universal metrics
3. Aggregate mean LCF per grid point
4. Plot LCF heatmap. Mark Run 1 (0.002, 0.20) and Run 2 (0.005, 0.05) as anchor points
5. Fit logistic boundary if gradient is clear enough — this is the "strategy selection boundary"

### 6.4 Terrain generalization sub-experiment
Replicate a 3×3 sub-grid (9 conditions × 3 seeds = 27 training runs) under Perlin terrain and energy-mask terrain. Compare LCF heatmaps across terrain types. Key question: does strategy differentiation survive terrain change?

| Terrain type | Expected result if claim holds | Action if fails |
|-------------|-------------------------------|----------------|
| Sine (default) | Clear LCF gradient | — |
| Perlin | Similar LCF gradient | Claim generalizes |
| Energy mask | LCF gradient may differ (localized resources) | Characterize terrain-dependence |

### 6.5 Cross-condition transfer (incorporated from Stage 5)
Already specified above. Confirm that both baselines show degraded or qualitatively different performance at each other's training conditions.

### 6.6 1D parameter sub-sweeps
Fix REPRODUCTION_THRESHOLD = 0.10, sweep ENERGY_DECAY over all 5 values. Fix ENERGY_DECAY = 0.003, sweep REPRODUCTION_THRESHOLD over all 5 values. Report LCF for each. Isolates which parameter drives strategy differentiation.

### Go / No-Go
- **Go:** Clear LCF gradient in 2D grid, anchor points in expected positions, gradient visible in 1D sweeps
- **No-Go (soft):** LCF varies but no clear gradient. Noisy fitness landscape; report as such
- **No-Go (hard):** LCF uniform across all 25 conditions. Claim 1 fails; reframe as descriptive paper about TNCA producing stable colonies

**Runs:** Main sweep: 75 training + 225 evaluation; Terrain sub-experiment: 54 training + 162 evaluation; 1D sweeps: included in main grid. Total: ~516 runs

---

## Stage 7 — Robustness (R8)
*Results not artifacts of specific hyperparameter choices.*

### Variables

| Variable | Values tested | Baseline |
|----------|--------------|---------|
| Population size | 8, **16**, 32 | 16 |
| Mutation rate | 0.005, **0.01**, 0.02 | 0.01 |
| Mutation magnitude | 0.025, **0.05**, 0.10 | 0.05 |
| Grid size | 48×48, **72×72**, 96×96 | 72×72 |
| Seed count | 1, 2, 4 | 1 |

Seed count is added here as a robustness variable. Does the tiled strategy emerge specifically from single-seed dynamics, or does it persist under multi-seed initialization?

### Steps
1. Train under each non-baseline value at both thermodynamic conditions, 5 seeds each
2. Key check: ΔLCF preserved across variants?
3. Report CV of LCF across hyperparameter variants

**Runs:** ~13 variants × 2 conditions × 5 seeds = 130 training + 390 evaluation = ~520 runs

---

## Full Run Count

| Stage | Name | Runs | Priority |
|-------|------|------|---------|
| 0 | Baseline characterization | 20 | **Required** |
| 1 | Encoding A1 (incl. A1e) | 180 | **Required** |
| 2 | Thermodynamics A3 (incl. decay nonlinearity + parent restriction) | 800 | **Required** |
| 3 | Inheritance A2 | 110 | **Required** |
| 4 | Fitness function A5 | 240 | **Required** |
| 5 | Cross-condition transfer | 20 | **Required** |
| 6 | Training condition sweep (incl. terrain + 1D sweeps) | 516 | **Required** |
| 7 | Robustness R8 (incl. multi-seed) | 520 | High |
| **Total** | | **~2,406 runs** | |

**Minimum viable (Stages 0, 3, 5, 6 main grid):** ~671 runs. Covers baseline characterization, inheritance ablation, cross-condition transfer, and the training sweep. Sufficient to defend Claim 1 and Pillar 3. Stage 2 is required for Pillar 2; Stage 1 for Pillar 1.

**Fast-fail ordering:** Run Stage 0 → Stage 5 (20 runs, immediate) → Stage 6 first 9 conditions (27 runs) → go/no-go on Claim 1 before committing to full 75-run sweep or any pillar ablations.

---

## What Each Result Pattern Means

| Result | Thesis status |
|--------|--------------|
| Stage 0 passes (ΔLCF > 0.4) | Baselines established; proceed |
| Stage 5 shows cross-condition degradation | Strategies confirmed as distinct attractors |
| Stage 6 shows LCF gradient | Claim 1 grounded: thermodynamic regime shapes strategy |
| Stage 1 A1a > A1b in fitness AND ΔLCF | Pillar 1 grounded |
| Stage 2 shows ΔLCF collapse under some A3 variant | Pillar 2 grounded |
| Stage 2 decay ablations show ΔLCF collapse under A3g | Nonlinear decay causally implicated |
| Stage 3 A2a-on > A2a-random in Moran's I | Pillar 3 grounded |
| Stage 4 A5c eliminates ΔLCF | Pillar 4 grounded |
| All stages pass | Full four-pillar TNCA thesis defensible |
| Stage 6 fails | Reframe: descriptive framework paper; thermodynamic regime hypothesis not supported |
| Stage 2 A3f collapses ΔLCF | Parent-only restriction is causally responsible for strategy differentiation |
| Stages 2 decay ablations: ΔLCF survives all variants | Decay nonlinearity not causally implicated; simplify formula |
| Stage 7 multi-seed: ΔLCF preserved | Tiled strategy is not an artifact of single-seed dynamics |