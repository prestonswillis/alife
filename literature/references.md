# References and Source Mapping

This document maps each component of the methodology described in `main.md` to the source literature it draws from, and identifies what is not covered by the existing sources.

---

## Bibliography

**[1]** Mordvintsev, A., Randazzo, E., Niklasson, E., & Levin, M. (2020). Growing Neural Cellular Automata. *Distill*. https://doi.org/10.23915/distill.00023

**[2]** Niklasson, E., Mordvintsev, A., Randazzo, E., & Levin, M. (2021). Self-Organising Textures. *Distill*. https://doi.org/10.23915/distill.00027.003

**[3]** Stanley, K. O., D'Ambrosio, D. B., & Gauci, J. (2009). A Hypercube-Based Encoding for Evolving Large-Scale Neural Networks. *Artificial Life*, 15(2), 185–212.

**[4]** Miotti, P., Niklasson, E., Randazzo, E., & Mordvintsev, A. (2025). Differentiable Logic Cellular Automata: From Game of Life to Pattern Generation. *arXiv preprint*, arXiv:2504.09124.

**[5]** Mitchell, M., Hraber, P. T., & Crutchfield, J. P. (1993). Revisiting the Edge of Chaos: Evolving Cellular Automata to Perform Computations. *Santa Fe Institute Working Paper 93-03-014*.

**[6]** Gardner, M. (1970). Mathematical Games: The fantastic combinations of John Conway's new solitaire game "life". *Scientific American*, 223, 120–123.

**[7]** Langton, C. G. (1986). Studying Artificial Life with Cellular Automata. *Physica D: Nonlinear Phenomena*, 22(1–3), 120–149.

**[8]** Prigogine, I. (1977). Time, Structure and Fluctuations. Nobel Lecture, December 8, 1977. In *Nobel Lectures in Chemistry 1971–1980*. World Scientific.

**[9]** Wolfram, S. (2021, September 23). Charting a Course for "Complexity": Metamodeling, Ruliology and More. *Stephen Wolfram Writings*. https://writings.stephenwolfram.com/2021/09/charting-a-course-for-complexity-metamodeling-ruliology-and-more/

**[10]** Weiler, M., Hamprecht, F. A., & Storath, M. (2018). Learning Steerable Filters for Rotation Equivariant CNNs. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 849–858. https://arxiv.org/abs/1711.07289

**[11]** Daymude, J. J., Richa, A. W., & Weber, J. W. (2021). Bio-Inspired Energy Distribution for Programmable Matter. In *Proceedings of the 22nd International Conference on Distributed Computing and Networking (ICDCN)*. https://arxiv.org/abs/2007.04377

**[12]** Etherington, T. R. (2022). Perlin noise as a hierarchical neutral landscape model. *Web Ecology*, 22, 1–6. https://we.copernicus.org/articles/22/1/2022/

---

## Methodology → Source Mapping

### Grid-based cellular automaton substrate
*2D grid of cells updated synchronously by a uniform local rule; topology_matrix as the living/dead mask.*

- **[6] Gardner / Conway (1970):** Foundational 2D grid CA with birth, survival, and death rules determined by local neighborhood counts. Establishes the conceptual substrate of a discrete grid where each cell's next state is a function only of its immediate neighbors.
- **[7] Langton (1986):** Extends CA as a substrate for artificial life. Argues that molecular-level functional roles (transport, structure, regulation) can be embedded in CA dynamics. Directly motivates the biological framing of the grid simulation.
- **[9] Wolfram (2021):** Argues that complex, lifelike behavior arises from simple, uniform local rules. Motivates pursuing an emergent organism from a minimal rule set rather than an explicitly programmed one.
- **[1] Mordvintsev et al. (2020):** Uses a 2D CA grid as the morphogenesis substrate; cells are updated in parallel each tick; a "living cell mask" (equivalent to topology_matrix) gates which cells are active.

### Neural network as the per-cell update rule (EnergyDistributionCNN)
*The same CNN is applied to every cell each tick; output channels control energy proportions, sharing rate, and hidden state.*

- **[1] Mordvintsev et al. (2020):** Primary source. Introduces the architecture of using a shared neural network as the CA update rule applied uniformly to every cell. The 3×3 neighborhood perception field, softmax output channels, and the single-seed growth paradigm all originate here.
- **[2] Niklasson et al. (2021):** Extends the NCA architecture to pattern generation; introduces and analyzes per-cell hidden state channels beyond the visible state, directly motivating the hidden_channels tensor in the implementation.
- **[4] Miotti et al. (2025):** Further context for learned local CA update rules and their properties (discreteness, locality, learnability); confirms the NCA design space within which this work sits.

### Oriented / rotation-equivariant perception (_rotate_proportions_8way, 8-bucket orientation)
*Each cell maintains a rotation angle; the 3×3 output proportions are rotated from cell-local frame to world frame before application.*

- **[1] Mordvintsev et al. (2020):** Experiment 4 ("Rotating the Perceptive Field") introduces rotation-equivariant perception kernels so that the CA rule is agnostic to absolute orientation. The concept of snapping cell orientation to discrete buckets and rotating perception accordingly is established here.
- **[2] Niklasson et al. (2021):** The "Cell alignment" parameter and rotation visualization in Self-Organising Textures further develops orientation as an explicit per-cell state.

### CPPN for indirect encoding of CNN weights (BasicCPPN)
*A 3-layer MLP maps spatial/channel coordinates [radial_distance, in_ch_norm, out_ch_norm] → weight values; used to initialize and regenerate conv1 and conv2.*

- **[3] Stanley et al. (2009):** Primary and essentially sole source. Introduces Compositional Pattern-Producing Networks (CPPNs) as an indirect encoding for neural network connectivity. The key idea — that a CPPN takes geometric coordinates as input and outputs connection weights, exploiting spatial regularity — is used directly. The use of tanh activations and normalized coordinate inputs also comes from HyperNEAT.

### Genetic algorithm for evolving the CNN (CNNGeneticAlgorithm)
*Population of CNNs; select fittest; crossover by copying parent CPPN weights; mutate CPPN parameters; regenerate conv kernels.*

- **[5] Mitchell et al. (1993):** Primary source for applying a genetic algorithm to evolve CA rules. Establishes fitness-based selection, crossover, and mutation as the mechanism for finding CA rules that exhibit target behaviors. The overall GA loop (evaluate → select fittest → crossover → mutate → repeat) maps directly.
- **[3] Stanley et al. (2009):** HyperNEAT is itself a neuroevolution system; evolving CPPN parameters rather than direct weights is the approach taken here, in direct alignment with HyperNEAT's indirect encoding strategy.

### Hidden state channels per cell
*hidden_channels (1, H, W) binary tensor; updated by CNN each tick; inherited by child cells at birth.*

- **[1] Mordvintsev et al. (2020):** Hidden state channels are part of the original NCA cell state vector; cells carry state beyond the visible RGB+alpha channels.
- **[2] Niklasson et al. (2021):** Dedicated "Hidden States" section analyzes what hidden channels learn; motivates the use of a binary hidden state as a learned signaling mechanism between cells.

### Dissipative structure / thermodynamic framing
*Energy flows in from terrain (harvest), dissipates through decay and death (destroyed_energy), and is shared between cells. Total energy is conserved across the system.*

- **[8] Prigogine (1977):** Primary conceptual source. Introduces dissipative structures: organized systems maintained by continuous energy throughput from the environment, far from thermodynamic equilibrium. The organism in this simulation is explicitly such a structure — it maintains spatial organization only so long as it continues to harvest energy from terrain and dissipate it through decay. The separation of entropy/energy into inflowing (harvest), internally redistributed (sharing), and outflowing/destroyed (decay, death) terms mirrors Prigogine's dS_e / dS_i decomposition.
- **[7] Langton (1986):** Describes molecular transport as a biomolecular role implemented by virtual automata. The energy sharing mechanism (cells transport energy to neighbors) directly parallels Langton's "transport" functional role.

### Complexity from simple local rules (overall motivation)
- **[9] Wolfram (2021):** Argues for studying systems where complex, lifelike behavior emerges from minimal, uniform rules rather than being explicitly programmed. Motivates the project's fundamental research question.
- **[6] Gardner / Conway (1970):** Demonstrates that surprisingly rich collective behavior (gliders, oscillators, unbounded growth) emerges from three birth/death rules — the proof-of-concept that local simplicity generates global complexity.

### Learnable local rules for CA
- **[4] Miotti et al. (2025):** Frames learned CA update rules as a design space distinct from hand-crafted rules; supports the use of a learned (evolved) neural update rule rather than a manually specified one.

### Oriented convolution via 8-way rotation buckets (_rotate_proportions_8way, _make_bucket_offsets)
*The 3×3 proportion output is rotated from cell-local to world frame by snapping each cell's orientation angle to one of 8 discrete C₈ buckets and permuting ring positions accordingly.*

- **[10] Weiler et al. (2018):** Introduces steerable filter CNNs that are equivariant under the C₈ rotation group (8 orientations at 45° increments) — the same discrete symmetry group used here. Establishes the theoretical basis for representing per-cell orientation as a discrete bucket index and permuting filter responses accordingly.

### Energy distribution from seed to growing colony
*shareable energy is distributed outward through a tree-rooted at seed cells; parent cells supply children; capacity constraints prevent overflow.*

- **[11] Daymude et al. (2021):** Presents a bio-inspired algorithm for distributing energy through a particle system from a root (seed) node via module-to-module transfer, with each particle having a finite energy capacity. The tree-structured propagation from a single energy-access node directly parallels the seed→child energy flow, and the bounded-capacity design mirrors the `(1 - energy)` capacity constraint.

### Perlin noise terrain (Environment type 3)
*Multi-octave 3D Perlin noise sliced at time t; normalized and power-shaped; used as a spatially structured energy landscape.*

- **[12] Etherington (2022):** Establishes Perlin noise as a scientifically grounded neutral landscape model with hierarchical spatial structure controlled by octaves, lacunarity, and persistence — exactly the parameters used in `_generate_perlin_terrain`. Provides ecological justification for using multi-octave Perlin noise as a spatially heterogeneous resource distribution.

---

## Methodology Not Covered by Sources

The following components of the implementation have no clear precedent in the source literature and appear to be original contributions:

**Terrain generation — sine wave and energy-mask types.** The sine-wave product terrain with radial decay and the energy-mask patch type are custom procedural designs with no source. The Perlin noise terrain (type 3) is now grounded in Etherington [12], but the specific use of multi-octave 3D Perlin sliced through time as an animated energy landscape, and the other two terrain modes, remain original.

**Energy harvest mechanism.** The formula `harvest = min(terrain, sharing_rate × ENERGY_HARVEST_RATE)` linking organism sharing rate to the rate of extraction from a depleting local resource is not derived from any source. Daymude et al. [11] handles energy distribution between particles but not harvesting from a dynamic terrain.

**Parent-child relationship and directed birth.** The `parent_giver_dir` tensor, dominant-giver-direction logic at birth, and rotation snap so that a newborn cell faces away from its parent are original mechanisms with no equivalent in any cited source. NCA papers grow from a seed without modeling explicit parent-child genealogy.

**Sharing energy protocol with capacity constraints and source removal.** The specific mechanism — softmax proportions over 9 neighbor slots, parent-only income restriction for child cells, seed-only income restriction for root cells, capacity clamping, and the source-removal scaling to conserve total exchanged energy — is custom. Daymude et al. [11] handles tree-rooted energy propagation with capacity constraints but does not use learned proportional distribution or the parent/seed income restrictions.

**Reproduction threshold and pending birth energy.** The pattern of accumulating incoming energy in `pending_birth_energy` during `compute_energy` and committing it only when `compute_topology` confirms birth is an original bookkeeping design not found in any source.

**Binary sharing rate inherited at birth.** The parent's hidden channel value (0 or 1) mapping to SHARING_OFF_VALUE / SHARING_ON_VALUE in the child is an original mechanism for propagating behavioral phenotype through lineage.

**Explicit thermodynamic bookkeeping.** While Prigogine [8] provides the conceptual motivation for a dissipative structure, the quantitative implementation — tracking `destroyed_energy` as an inaccessible sink, asserting conservation of `sum(energy) + sum(terrain) + sum(pending_birth_energy) + destroyed_energy` per tick — is an original engineering choice not described in any source.

**Cumulative cell count as fitness function.** The fitness metric (sum of living cell counts over all simulation ticks, with early termination at extinction) is not derived from any cited source. Mitchell et al. [5] use a density-classification task as their fitness criterion; no source uses integrated colony size.

**Oriented convolution implementation detail.** Weiler et al. [10] provides the theoretical basis for C₈-equivariant convolution, but the specific implementation via precomputed `_bucket_offsets` and `torch.gather` on ring indices is an original efficient encoding not described in the literature.
