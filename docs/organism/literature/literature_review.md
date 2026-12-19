# Literature Review: Novelty Assessment

This document surveys the most closely related prior work and articulates how this simulation's methodology and empirical results are novel. The review is organized around six specific novelty claims.

---

## 1. Background and Context

This simulation combines three research threads — neural cellular automata (NCA), indirect genetic encoding via compositional pattern-producing networks (CPPN), and energy-conserving artificial life substrates — in a configuration that has not appeared together in the prior literature. The sections below survey each thread and identify the gap this work occupies.

---

## 2. Neural Cellular Automata (NCA)

**Mordvintsev et al. (2020). Growing Neural Cellular Automata. *Distill*.** The foundational paper for NCA. A shared convolutional network acts as the per-cell update rule on a 2D grid; cells update synchronously; a living-cell mask gates activity. The network is trained by gradient descent to grow a target image from a single seed. Key limitations relative to this work: (1) the update rule is trained by supervised gradient descent against a target pattern — no evolution, no fitness function; (2) cells carry no energy; there is no resource economy, no harvesting, no decay, no conservation law; (3) the NCA has no concept of parent-child lineage; (4) while rotation-equivariant perception is explored in one experiment, the implementation differs from the C₈ bucket method used here.

**Niklasson et al. (2021). Self-Organising Textures. *Distill*.** Extends NCA to texture generation; introduces and analyzes per-cell hidden state channels. No energy substrate, no evolution, no lineage. Confirms that hidden state channels can carry learned signals between cells, but these channels are never inherited across reproduction events — there is no mechanism for developmental state to propagate through a colony's growth.

**Petri Dish NCA (PD-NCA, Sakana AI, 2025).** Multiple NCA agents coexist in a shared "petri dish" and compete by self-replication, each maintaining its own continuously updated neural parameters via ongoing gradient descent. Introduces multi-agent NCA competition and open-ended adaptation. However, the update rule itself is learned by gradient descent during the simulation (learning-in-the-loop), not evolved offline by a genetic algorithm. There is no energy economy; competition is based on spatial occupation, not resource harvesting. No CPPN indirect encoding. No parent-child hidden-state inheritance. No thermodynamic bookkeeping.

**HyperNCA (Najarro et al., 2022, arXiv:2204.11674).** Uses an NCA operating on a high-dimensional substrate whose values are interpreted as the weights of a target network. This is the inverse relationship from what is done here: HyperNCA uses NCA to *generate* a neural network's weights developmentally, whereas this simulation uses a CPPN to generate the NCA's convolutional weights. HyperNCA is trained by gradient-based meta-learning; it does not use a genetic algorithm. No energy substrate, no conservation law, no parent-child lineage.

---

## 3. CPPN Indirect Encoding

**Stanley, D'Ambrosio & Gauci (2009). A Hypercube-Based Encoding for Evolving Large-Scale Neural Networks. *Artificial Life* 15(2):185–212.** Introduces HyperNEAT, where a CPPN maps geometric coordinates of connection endpoints to connection weights. This is the primary source for the indirect encoding concept. The key difference: HyperNEAT evolves the CPPN topology as well as weights using NEAT; this simulation holds the CPPN topology fixed (3-layer MLP) and evolves only the weights using a simple GA.

**CA-NEAT (Nichele, Ose, Risi & Tufte, 2017). *IEEE Transactions on Cognitive and Developmental Systems* 10(3):687–700.** The closest prior work for the CPPN-as-CA-encoding idea. CA-NEAT uses a CPPN (evolved with NEAT) to directly compute the next cell state from a neighborhood — the CPPN *is* the CA update rule. This simulation differs in two important ways: (1) the CPPN does not directly compute cell states; instead, it generates the *weight tensors* of a CNN, which is then the update rule (CPPN → CNN weights → CA update); (2) CA-NEAT evolves CPPN topology with NEAT, whereas this simulation uses a fixed-topology CPPN and evolves weights with a simple GA, significantly reducing the search space while coupling CPPN evolution to a convolutional architecture. CA-NEAT does not model energy, resource harvesting, or parent-child lineage.

**Coralai (Barbieux, ALife 2024, arXiv:2406.09654).** NCA ecosystems where organisms evolve via HyperNEAT and interact with a user-defined physics and "weather" substrate. Coralai allows multi-species CA ecosystems with emergent competition, resource depletion cycles, and symbiosis. It is the closest prior work to the ecological framing. However: Coralai uses HyperNEAT for topology evolution (NEAT-based, not a simple GA); the energy/physics substrate is user-defined per experiment rather than arising from a principled thermodynamic model; and the paper does not report quantitative energy conservation across ticks, a `destroyed_energy` sink, or parent-child hidden-state inheritance.

---

## 4. Energy Conservation and Thermodynamic Grounding

**Chan (2019). Lenia: Biology of Artificial Life. *arXiv*:1812.05433.** Continuous CA generalizing Conway's Life with smooth state transitions. Self-organized spatially localized patterns ("creatures") emerge. No discrete energy economy; no resource harvesting; patterns arise from rule-parameter settings rather than from energy constraints.

**Plantec et al. (2023/2025). Flow-Lenia: Towards open-ended evolution in cellular automata through mass conservation and parameter localization. *Artificial Life* 31(2):228–248.** The most directly overlapping work on energy conservation in CA. Flow-Lenia introduces a mass conservation constraint into Lenia: total mass (analogous to energy) is preserved across cells by making inter-cell flow a function of local mass differences. This produces stable spatially localized patterns that would otherwise disperse. Flow-Lenia's approach to conservation is fundamentally different from this simulation's: (1) Flow-Lenia uses continuous mass flow with a physics-derived conservation law; this simulation uses discrete energy tokens with explicit harvesting, sharing, decay, and a `destroyed_energy` accounting sink that prevents energy from disappearing silently. (2) Flow-Lenia does not model an external energy source (terrain) that organisms must harvest — mass is simply preserved among cells. (3) Flow-Lenia does not use a neural network as the update rule, nor CPPN indirect encoding, nor a genetic algorithm. (4) Flow-Lenia does not model parent-child lineage or inheritance of internal state. The combination of Prigoginian dissipative structure framing with strict per-tick bookkeeping (`sum(energy) + sum(terrain) + sum(pending_birth) + destroyed_energy = const`) is not found in Flow-Lenia or any surveyed CA work.

**Daymude, Richa & Weber (2021). Bio-Inspired Energy Distribution for Programmable Matter. *ICDCN*. arXiv:2007.04377.** Presents an algorithm for distributing energy through a particle system from a root node via bounded-capacity module-to-module transfer. Provides the theoretical basis for tree-structured energy propagation with capacity constraints. Does not model terrain harvesting, organism decay, or neural update rules.

---

## 5. Epigenetic and Parent-Child Inheritance

**Vadée-Le-Brun et al. (2015). Epigenetic inheritance speeds up evolution of artificial organisms. *ECAL 2015*.** Studies how epigenetic markers inherited from parent to offspring across evolutionary generations accelerate fitness improvement in a population of artificial organisms. This operates at the *evolutionary* timescale (parent organism to offspring organism across reproductions). This simulation's hidden-state inheritance operates at the *developmental* timescale within a single run: when a cell reproduces, the parent cell's binary hidden-channel value (which controls sharing behavior) is directly copied to the child cell born adjacent to it. This is a fundamentally different mechanism — intra-run developmental state propagation, not inter-generation epigenetic inheritance. No NCA paper surveyed implements birth-time propagation of a learned internal state from parent cell to child cell.

---

## 6. Morphological Phase Transitions

**Langton (1986). Studying Artificial Life with Cellular Automata. *Physica D* 22:120–149.** First systematic study of phase transitions in CA parameter space: ordered, complex, and chaotic phases as a function of rule "λ" parameter. Establishes the conceptual framework. Langton's transitions are in rule-table space for discrete, hand-coded CA rules — not in the parameter space of a CNN-based update rule evolved by a GA.

**Mitchell, Hraber & Crutchfield (1993). Revisiting the Edge of Chaos. *SFI Working Paper 93-03-014*.** Evolves CA rules with a GA for a density classification task. Finds transitions between behavioral regimes as rule parameters change. Does not use neural networks, CPPNs, or an energy substrate.

This simulation observes two qualitatively distinct morphological phases across two runs: a *tiled colony* phase (Run 1: ENERGY_DECAY=0.002, REPRODUCTION_THRESHOLD=0.2, 4,112 cells in a spatially periodic tiled pattern) and a *single-blob* phase (Run 2: ENERGY_DECAY=0.005, REPRODUCTION_THRESHOLD=0.05, 886 cells in a compact blob with red periphery and white core). These two morphologies correspond to different parameter regimes of the same evolved CNN rule — a bifurcation in the morphological behavior of the same update function controlled by thermodynamic parameters. No prior NCA paper reports parameter-controlled morphological phase transitions of this kind, and no CA-with-evolution paper observes them in conjunction with an energy substrate.

---

## 7. Orientation-Equivariant NCA

**Weiler, Hamprecht & Storath (2018). Learning Steerable Filters for Rotation Equivariant CNNs. *CVPR*. arXiv:1711.07289.** Establishes steerable filter CNNs equivariant under the C₈ rotation group (8 orientations, 45° apart). Mordvintsev et al. (2020) explores rotation-equivariant perception in NCA but uses a different approach (learned Sobel-like filters in world frame). This simulation uses C₈ bucket indexing with `torch.gather` on precomputed ring offsets (`_bucket_offsets`) to rotate 3×3 proportion tensors from the cell-local frame into the world frame — an efficient GPU-native implementation not described in either the NCA or steerable-filter literature.

---

## 8. Summary of Novelty Claims

| Claim | Closest prior work | Key differentiator |
|---|---|---|
| CPPN generates CNN weights (not cell states directly) | CA-NEAT (Nichele et al. 2017) | CPPN → conv kernel weights → fixed-topology CNN; simple GA not NEAT topology search |
| Hidden-state inheritance at cell birth | Niklasson et al. 2021 (hidden channels) | Propagation of hidden channel value from parent cell to child at birth-time; no NCA paper does this |
| Discrete thermodynamic bookkeeping with destroyed_energy sink | Flow-Lenia (Plantec et al. 2023) | Explicit per-tick conservation assertion; terrain as external source; discrete token bookkeeping vs. continuous mass flow |
| Terrain harvesting linked to sharing rate | Daymude et al. 2021 | `min(terrain, sharing_rate × HARVEST_RATE)` coupling organism phenotype to harvesting efficiency; no source covers this |
| Oriented C₈ convolution via torch.gather ring permutation | Weiler et al. 2018 | GPU-native implementation using precomputed bucket offsets; not in NCA literature |
| Morphological phase transitions under thermodynamic parameter control | Langton 1986, Mitchell et al. 1993 | Phase transitions in CNN-NCA update rule parameter space with energy substrate; not previously reported |
| Multi-organism GA evolution of NCA rules (not gradient-based) | CA-NEAT, PD-NCA | Simple GA over fixed-topology CPPN weights; no gradient signal; fitness = integrated living-cell count |

---

## 9. Works Surveyed

- Chan, B. W.-C. (2019). Lenia: Biology of Artificial Life. *arXiv:1812.05433*. https://arxiv.org/abs/1812.05433
- Daymude, J. J., Richa, A. W., & Weber, J. W. (2021). Bio-Inspired Energy Distribution for Programmable Matter. *ICDCN*. https://arxiv.org/abs/2007.04377
- Gardner, M. (1970). The fantastic combinations of John Conway's new solitaire game "life". *Scientific American*, 223, 120–123.
- Langton, C. G. (1986). Studying Artificial Life with Cellular Automata. *Physica D*, 22(1–3), 120–149.
- Mitchell, M., Hraber, P. T., & Crutchfield, J. P. (1993). Revisiting the Edge of Chaos. *SFI Working Paper 93-03-014*.
- Mordvintsev, A., Randazzo, E., Niklasson, E., & Levin, M. (2020). Growing Neural Cellular Automata. *Distill*. https://doi.org/10.23915/distill.00023
- Najarro, E., Sudhakaran, S., Glanois, C., & Risi, S. (2022). HyperNCA: Growing Developmental Networks with Neural Cellular Automata. *arXiv:2204.11674*. https://arxiv.org/abs/2204.11674
- Nichele, S., Ose, M. B., Risi, S., & Tufte, G. (2017). CA-NEAT: Evolved Compositional Pattern Producing Networks for Cellular Automata Morphogenesis and Replication. *IEEE Transactions on Cognitive and Developmental Systems*, 10(3), 687–700. https://ieeexplore.ieee.org/document/8004527/
- Niklasson, E., Mordvintsev, A., Randazzo, E., & Levin, M. (2021). Self-Organising Textures. *Distill*. https://doi.org/10.23915/distill.00027.003
- Barbieux, A. A. (2024). Coralai: Intrinsic Evolution of Embodied Neural Cellular Automata Ecosystems. *ALife 2024 Conference Proceedings*. https://arxiv.org/abs/2406.09654
- Plantec, E., Hamon, G., Etcheverry, M., Oudeyer, P.-Y., Moulin-Frier, C., & Chan, B. W.-C. (2023/2025). Flow-Lenia: Emergent Evolutionary Dynamics in Mass Conservative Continuous Cellular Automata. *Artificial Life*, 31(2), 228–248. https://direct.mit.edu/artl/article/31/2/228/130572
- Prigogine, I. (1977). Time, Structure and Fluctuations. Nobel Lecture. In *Nobel Lectures in Chemistry 1971–1980*. World Scientific.
- Sakana AI (2025). Petri Dish Neural Cellular Automata. https://sakana.ai/pd-nca/
- Stanley, K. O., D'Ambrosio, D. B., & Gauci, J. (2009). A Hypercube-Based Encoding for Evolving Large-Scale Neural Networks. *Artificial Life*, 15(2), 185–212.
- Vadée-Le-Brun, Y., Charbonneau, M., & Huneman, P. (2015). Epigenetic inheritance speeds up evolution of artificial organisms. *ECAL 2015*.
- Weiler, M., Hamprecht, F. A., & Storath, M. (2018). Learning Steerable Filters for Rotation Equivariant CNNs. *CVPR*, 849–858. https://arxiv.org/abs/1711.07289
- Wolfram, S. (2021). Charting a Course for "Complexity." *Stephen Wolfram Writings*. https://writings.stephenwolfram.com/2021/09/charting-a-course-for-complexity-metamodeling-ruliology-and-more/
