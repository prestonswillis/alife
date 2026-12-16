# Run da6f — evolved Hamiltonians that entangle two modes

**Verdict:** Evolution found Hamiltonians for two coupled bosonic modes that raise their entanglement from 0.07 to about 1.5 (target 1.39); fitness rose from 0.24 to 3.30 of a possible 3.84, with the largest single gain (1.23 of 3.06) in one jump at generation 156.

| | |
|---|---|
| run | `da6f` (named after commit `da6f0a2`; no job file) |
| name | Two-mode entanglement |
| family | Quantum — entanglement target |
| last updated | 2026-06-01 |
| status | generation 236 / 500 (training stopped) |
| best training fitness | 3.3035 |
| code | commit `da6f0a2` (“quantum”), `quantum/physics.py` |
| best checkpoint | `data/history/quantum_da6f_gen236_3.303536.pt` |

## 1. Question

Can a genetic algorithm find Hamiltonians that drive two coupled quantum modes from their empty state to a chosen amount of entanglement, and keep them there?

## 2. Methods

Two bosonic modes A and B, each truncated at 16 levels, each with an evolved matrix M (Hamiltonian H = ½(M + M†)), coupled by a fixed beam splitter g = 0.1. From the vacuum the joint state evolves for 200 steps of dt = 0.01 (the checkpoint's own setting; `config.py` at the commit says 1,000). With S the entanglement entropy of A and n = 16, a step scores S(ln n − S), which peaks at S* = ½ ln 16 ≈ 1.39 with 1.92; fitness is the final step's score plus the mean over all steps (at most 3.84). Population 10; the best half survive and each has one mutated child (noise 0.1).

## 3. Results

| generation | fitness | entanglement S | participation ratio |
|--:|--:|--:|--:|
| 0 | 0.245 | 0.07 | 2.2 |
| 50 | 0.671 | 0.21 | 6.6 |
| 100 | 1.180 | 0.40 | 19.0 |
| 155 | 1.745 | 0.65 | 45.2 |
| 156 | 2.972 | 1.60 | 107.0 |
| 200 | 3.254 | 1.53 | 103.3 |
| 235 | 3.304 | 1.49 | 83.4 |

For 155 generations entanglement crept up by about 0.004 per generation. At generation 156 one mutation took it from 0.65 to 1.60, past the target, and the state spread over 107 basis states instead of 45. The remaining 80 generations brought S back toward the target (1.49) and fitness from 2.97 to 3.30.

The viewer shows the joint photon-number distribution |ψ(n_A, n_B)|² of the best Hamiltonian over its 200 steps: it starts as one bright cell (both modes empty) and spreads over the grid as S rises. Replayed with the frozen code of commit `da6f0a2` (`web_viewer/sims/vendor/quantum_2026`): 3.3035, the saved score; the checkpoints saved after generations 155 (1.7448) and 156 (2.9719) also replay exactly.

## 4. Discussion

The search found the target region, but not by steady climbing: small mutations improved S slowly until one large change crossed most of the remaining gap at once. At 86% of the maximum, the shortfall is mostly the early steps, when S is still low, which the mean over steps counts against it.
