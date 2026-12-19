# Developmental Encodings for Soft Robots / Voxel Creatures, and Recent (2023–2026) NCA Literature: Prior-Art Sweep for "Grow a Structure from a Seed to Optimize Surface/Volume, Transport, or Fractal Geometry"

Search date: 2026-12-13. About 20 searches and fetches. Items I only saw in search-result snippets, without opening the primary page, are marked **[unverified]**. Several arXiv IDs from 2026 (26xx.xxxxx) were checked by opening the arXiv abstract page, and those are marked **[verified abstract]**.

## (A) Developmental / generative encodings for soft robots and voxel creatures, and any with surface, volume, porosity, or resource-capture objectives

### Takeaway
The evolutionary-robotics canon almost always optimizes **locomotion**. Examples are CPPN-NEAT soft robots, Kriegman's developmental robots, xenobots, Horibe's NCA soft robots, Evolution Gym and Sims. Plant-like or sessile variants optimize **phototropism**, and xenobots optimize **cell-gathering/replication**. Surface-to-volume (S/V) shows up mainly as a *measured descriptor*. The closest prior art is **Basanta, Miodownik & Baum (PLoS Comp Biol 2008)**. That work used a hand-encoded (GA-evolved) rule-based 3D cellular automaton, grown from a single cell, with an explicit **surface-to-volume-ratio fitness target**. It was not learned or neural, and it targeted a fixed ratio for shape stability rather than maximizing a transport or exchange function. It must be cited.

### Cited Findings

**Closest prior art: an explicit S/V objective with a developmental CA**
- Basanta D, Miodownik M, Baum B. "The Evolution of Robust Development and Homeostasis in Artificial Organisms." *PLoS Comput Biol* 4(3): e1000030, 2008. Key details:
  - Organisms develop on a 50×50×50 cubic lattice, starting from "a single occupied cell in an empty lattice."
  - Every cell runs the same genome: a linear list of 100 integer rules. Each rule sets an action (divide, move, die, or an anti-action) and triggers based on division count, time, or the occupancy of the 26 neighbours.
  - A genetic algorithm (GA) evolves the rules. Fitness is a weighted sum of three terms: (i) **surface-to-volume ratio in a target range** (Methods say 0.5–0.8, and the Fig. 1 caption says 0.8, so the paper is internally inconsistent), (ii) shape stability across steps 50, 100 and 150, and (iii) penalties for fragmented bodies and for crossing the lattice boundary.
  - The paper gives no explicit formula for S/V.
  - [PLoS CB](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1000030) [verified full page]
- Auerbach JE & Bongard JC (2014), *PLoS Comput Biol*, "Environmental influence on the evolution of morphological complexity in machines." This work used CPPN-encoded morphologies and **measured** the surface-area-to-volume ratio and bounding-box ratio as morphology metrics. It reports that the ratio was significantly greater (morphologies less space-filling) in most experimental environments. S/V appears to be a descriptor here, not the fitness. — [Vassar PDF](https://pages.vassar.edu/evodevorobotics/files/2014/10/Auerbach-Bongard-2014.pdf) **[unverified: snippet only; PDF not machine-readable]**
- An evo-devo GRN structural-design paper found that evolved GRNs grew structures that reduced both volume and maximum deflection. It also found that evolution favoured GRNs that stop dividing in order to keep volume low. — "Evolving Novel Gene Regulatory Networks for Structural Engineering Designs," *Artificial Life* 30(4):466 (2024), [MIT Press](https://direct.mit.edu/artl/article/30/4/466/124052/Evolving-Novel-Gene-Regulatory-Networks-for) **[unverified: snippet only]**
- Lipson-lab generative encoding for 3D objects produced emergent branching, tree-like objects. — "Evolving Three-Dimensional Objects with a Generative Encoding Inspired by Developmental Biology," [ResearchGate](https://www.researchgate.net/publication/224828062_Evolving_Three-Dimensional_Objects_with_a_Generative_Encoding_Inspired_by_Developmental_Biology) **[unverified: snippet only]**

**CPPN / voxel soft robots (locomotion)**
- Cheney, MacCurdy, Clune, Lipson (GECCO 2013), "Unshackling Evolution." Used a CPPN-NEAT generative encoding of voxel soft robots in VoxCAD. The generative encoding produced regular "tissue" patterns and fast locomotion, while a direct encoding gave no regularity and poor performance. The objective was locomotion only. — [UVM PDF](https://www.uvm.edu/neurobotics/pubs/pdf/2013_CheneyMacCurdyCluneLipson_UnshacklingEvolution_GECCO.pdf)
- Corucci, Cheney, Kriegman, Bongard, Laschi (2017), "Evolutionary Developmental Soft Robotics as a Framework to Study Intelligence and Adaptive Behavior in Animals and Plants," *Frontiers in Robotics and AI* 4:34. Key details:
  - Section 3.2 covers plant-like creatures from Corucci et al. 2016 (ALIFE XV).
  - The robots are fixed to the ground, use CPPN-encoded volumetric growth, and are **rewarded for phototropism**.
  - The simulator is VoxCAD/evosoro.
  - The evolved robots formed symmetric branching structures.
  - Stiffness strongly affected results.
  - No surface-area, volume or resource-capture objective is used.
  - [Frontiers](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2017.00034/full) [verified full page]
- Kriegman, Cheney, Bongard (2018), "How morphological development can guide evolution" (*Sci Rep* 8). Body shape changes during a robot's lifetime, and heterochronic mutations then canalize the best body plan. The objective was locomotion. — [arXiv 1711.07387](https://arxiv.org/abs/1711.07387); [Sci Rep](https://link.springer.com/10.1038/s41598-018-31868-7)

**Xenobots**
- Kriegman, Blackiston, Levin, Bongard (2021), "Kinematic self-replication in reconfigurable organisms," *PNAS* 118(49): e2112672118. An AI search over shapes found a Pac-Man-like "C" shape that gathers loose dissociated cells into offspring piles. The objective is the number and size of offspring, a collection or aggregation function, not surface area or volume. — [PMC8670470](https://pmc.ncbi.nlm.nih.gov/articles/PMC8670470); [UVM news](https://www.uvm.edu/news/story/team-builds-first-living-robots-can-reproduce)
- The original xenobots paper (Kriegman et al., "A scalable pipeline for designing reconfigurable organisms," *PNAS* 2020) optimized locomotion. **[not re-fetched; from background knowledge]**

**NCA soft robots**
- Horibe, Walker, Risi (2021), "Regenerating Soft Robots through Neural Cellular Automata," EuroGP 2021. An NCA grows voxel soft robots instead of a CPPN, because the NCA needs no global coordinates. Damaged robots partially regrow and regain locomotion. Code is at github.com/KazuyaHoribe/RegeneratingSoftRobots. — [arXiv 2102.02579](https://arxiv.org/abs/2102.02579); [Springer](https://link.springer.com/10.1007/978-3-030-72812-0_3)
- An extension (arXiv 2206.06674) first evolves locomotors and then trains the NCA by gradient descent to regrow them, regaining more than 80% of function after severe damage. — [ar5iv 2206.06674](https://ar5iv.labs.arxiv.org/html/2206.06674) **[snippet]**

**Developmental GRN animats**
- Joachimczak & Wróbel (and co-authors, 2013 AROB). Soft-bodied animats grow from a single cell under a gene regulatory network, and a GA evolves the GRN. The objective was locomotion. — [MMU e-space PDF](https://e-space.mmu.ac.uk/617696/11/Joachimczak_et_al_2013_animats_AROB.pdf) **[snippet]**

**Recent neighbours with physical but non-geometric objectives**
- "Designing morphologies of soft medical devices using cooperative neuro coevolution" (arXiv 2506.03847, 2025). This is a voxel morphology design paper with a device-function objective. — [arXiv](https://arxiv.org/pdf/2506.03847) **[snippet only; objective details unverified]**
- Auerbach & Bongard (GECCO 2010) evolved CPPN-NEAT 3D structures "capable of conserving momentum." — [EPFL PDF](https://infoscience.epfl.ch/record/191274/files/auerbach_bongard_gecco_2010.pdf?version=1) **[snippet]**

### Inferences
- I found no work in evolutionary or developmental soft robotics that **maximizes** an exchange function as its fitness. That covers surface area under a volume or mass budget, heat dissipation, light-capture area, filtering or feeding flux, or porosity, using either a learned or an evolved developmental rule. The two near hits each lack one element. Basanta 2008 uses an S/V target as one term among several, with a non-neural GA-evolved rule table and no transport physics. Corucci's plants use phototropism, which is a light-*seeking* displacement objective rather than an area or capture objective.
- Branching appears in this literature as an **emergent by-product**: Corucci's plants and Lipson's tree-like objects. Branching as an optimized target with a fractal-dimension or S/V metric was not found.
- A novelty claim should therefore be framed carefully: "a *learned* (gradient-trained or neural) local growth rule optimized for a *physical exchange or transport* objective under a resource budget." It should not be framed as "the first S/V objective for a developmental CA," because Basanta 2008 has that.

### Gaps
- Sims 1994 ("Evolving Virtual Creatures," SIGGRAPH; "Evolving 3D morphology and behavior by competition," ALIFE IV), Bongard & Pfeifer 2001 ("Repeated structure and dissociation of genotypic and phenotypic complexity in artificial ontogeny," GECCO), Doursat's morphogenetic engineering (e.g. Doursat, Sayama, Michel 2012/2013) and Evolution Gym (Bhatia et al., NeurIPS 2021, arXiv 2201.09863) were **not re-fetched** in this session. From background knowledge, all optimize locomotion, manipulation or shape-control tasks, and none uses S/V or transport objectives. This needs verification.
- Evolved antennas were mentioned only in passing in a review: Hornby/Lohn's NASA ST5 antenna, which used a generative or L-system-style representation. Its objective was an electromagnetic radiation pattern, not area or volume. I found no developmental-encoding heat sink. Searches for "evolved heat sink developmental encoding" returned nothing relevant.
- I did not find evolved sessile, sponge or coral creatures with feeding-flux objectives. One search was run, with no hits. Non-robotics morphogenesis models of corals and sponges, such as Kaandorp's DLA/accretive-growth coral models, exist but are hand-coded and out of scope here. **[background knowledge; unverified this session]**
- Auerbach & Bongard 2014: I could not confirm whether S/V was a fitness term or only a metric, because the PDF was unreadable.

## (B) Sweep of recent (2023–2026) NCA and learned-morphogenesis papers for seed-growth with surface/volume, transport, branching or fractal objectives

### Takeaway
None of the recent NCA papers checked trains a growth rule against surface-to-volume, perimeter, space-filling, fractal-dimension, branching or transport objectives. NCA objectives remain dominated by target-shape or texture matching, segmentation or classification, and replication or diversity. The most relevant adjacent threads are three. **Mass-conserving NCA** (MaCE 2025, Flow-Lenia, the neuro-fluid morphogenesis paper of Dec 2026) supply resource-budget machinery. **NCA for metamaterial microstructure growth** (Xiang & Wang, Jul 2026) uses mechanical, not transport, targets. **Functional-machine NCA** (Sudhakaran et al. 2021) still uses a target-voxel loss. Learned vascular or branching tree generation exists but is not NCA (VesselGPT, Autoregressive Frontier Expansion).

### Cited Findings

**Surveys and reviews (2026)**
- Lemke, Ihm, Kalkhof, …, Mukhopadhyay, "Applications of Neural Cellular Automata: State of the Art, Challenges and Opportunities," arXiv 2609.24595 (21 Sep 2026). The review focuses on medical imaging: segmentation, classification, registration, depth estimation and synthesis. Its abstract does not mention growth objectives such as surface, volume, branching or resource budgets, and "low-resource" refers to compute. — [arXiv](https://arxiv.org/abs/2609.24595) [verified abstract]
- Spitznagel & Keuper, "A New Kind of Network? Review and Reference Implementation of Neural Cellular Automata," arXiv 2604.24990 (27 Apr 2026; v2 12 May 2026). It offers a unified framework and notation and the NCAtorch library. The abstract does not mention physical or geometric morphology objectives. — [arXiv](https://arxiv.org/abs/2604.24990) [verified abstract]
- The 2025 survey "Neural cellular automata: applications to biology and beyond classical AI" notes that most NCA work minimizes distance to a pre-specified target shape. — [ResearchGate](https://www.researchgate.net/publication/395527390_Neural_cellular_automata_applications_to_biology_and_beyond_classical_AI) **[snippet]**

**Morphogenesis NCA papers (2025–2026)**
- Pio-Lopez, Hartl, Levin, "BraiNCA: brain-inspired neural cellular automata and applications to morphogenesis and motor control," arXiv 2604.01932 (2 Apr 2026). It adds attention, long-range connections and non-grid topologies, and reports better robustness and learning speed than vanilla NCA on morphogenesis and motor tasks. The morphogenesis targets are shapes, and no geometric or transport objective was seen. Code is at github.com/LPioL/BraiNCA. — [arXiv](https://arxiv.org/abs/2604.01932) **[snippet + abstract summary]**
- Hartl, Montero, Barylli, Risi, Levin, "On Growth and Form, and Function: Reusable Regulatory Handles Control Phenotypic Variation," arXiv 2609.29755 (24 Sep 2026). It applies LoRA adapters to pretrained NCAs. Rank-1 adapters scale grown 2D emoji horizontally and vertically, transfer zero-shot, and expose latent directions for scaling, style and symmetric fission. The targets are emoji shapes, not surface, volume or transport. This is relevant as a "size handle" precedent. — [arXiv](https://arxiv.org/abs/2609.29755) [verified abstract]
- Jain, Reimers, Nichele, "Self-Replicating Neural Cellular Automata: Quantifying Emergent Phenotypic and Genotypic Diversity in an Open-Ended Substrate," arXiv 2609.19902 (17 Sep 2026). Each cell is a small network that survives only by replicating with mutation, giving a 200×200 ecosystem and diversity metrics. It has no geometric or resource objective. — [arXiv](https://arxiv.org/abs/2609.19902) [verified abstract]
- Xiang & Wang, "One-Shot Generative Design for Disordered Metamaterials via Self-Organizing Neural Cellular Automata," arXiv 2607.14475 (16 Jul 2026, cs.CE). An NCA is trained from a single template to grow disordered microstructures, and steering the rules controls orientation, anisotropy and directional thickness to meet a heterogeneous mechanical-property map for multiscale mechanical cloaking. The abstract does not mention porosity, surface or transport objectives. **This is the closest "NCA grows a functional material" paper.** — [arXiv](https://arxiv.org/abs/2607.14475) [verified abstract]
- "Neural Cellular Automata: From Cells to Pixels," arXiv 2506.22899 (2025). It is a general framework, with task-specific losses for morphology growth and texture, including a volumetric 3D texture appendix. It has no S/V target. — [arXiv](https://arxiv.org/html/2506.22899v3) **[snippet]**
- "Mixtures of Neural Cellular Automata: A Stochastic Framework for Growth Modelling and Self-Organization," arXiv 2506.20486 (Jun 2025). It is a stochastic NCA for biological growth patterns that claims better robustness and more realistic growth. It is not geometric-objective-driven. — [arXiv](https://arxiv.org/pdf/2506.20486) **[snippet]**
- "Structured Fluctuations and the Information Dynamics of Self-Maintenance in Growing Neural Cellular Automata," arXiv 2607.12403 (2026). — [arXiv](https://arxiv.org/pdf/2607.12403) **[title only; unverified]**
- "Growing Isotropic Neural Cellular Automata" (Mordvintsev, Randazzo, Fouts, ALIFE 2022) and "Empowered Neural Cellular Automata" (Grasso & Bongard, arXiv 2205.06771, 2022). The latter adds empowerment as a secondary objective to target-shape morphogenesis. Both are shape-matching. — [ResearchGate](https://www.researchgate.net/publication/360383090_Growing_Isotropic_Neural_Cellular_Automata); [arXiv](https://arxiv.org/html/2205.06771v2)
- Sudhakaran et al., "Growing 3D Artefacts and Functional Machines with Neural Cellular Automata," arXiv 2103.08737 (ALIFE 2021). 3D NCAs in Minecraft grow castles, apartment blocks, trees and functional machines such as a caterpillar robot. The loss is still cross-entropy to a target voxel structure. — [arXiv](https://arxiv.org/abs/2103.08737)
- HyperNCA (Najarro, Sudhakaran, Glanois, Risi, arXiv 2204.11674) grows policy networks, not physical structures. — [arXiv](https://arxiv.org/pdf/2204.11674)

**Mass-conserving / resource-limited CA (relevant machinery for a volume or mass budget)**
- Papadopoulos & Guichard, "MaCE: General Mass Conserving Dynamics for Cellular Automata," arXiv 2507.12306 (2025). It is a general add-on that makes any CA, including Lenia and neural CA, mass-conserving. It reports solitons and "hints of intrinsic evolution in resource-constrained environments," because conserved quantities imply limited resources. — [arXiv](https://arxiv.org/html/2507.12306); [EPFL](https://infoscience.epfl.ch/server/api/core/bitstreams/3b3aac9a-43f7-4012-9d76-132ba8a3788c/content) **[snippet]**
- Flow-Lenia (Plantec et al., 2023) moves mass instead of creating it, so total mass is conserved, and a capacity threshold prevents unbounded accumulation. — via [MaCE / search snippet](https://arxiv.org/html/2507.12306) **[snippet]**
- "Evolutionary Neuro-Fluid Morphogenesis: A Differentiable Agent-Based Framework for Open-Ended Behavioral Adaptation in Mass-Conserving Cellular Automata," arXiv 2612.09488 (Dec 2026). It extends Flow-Lenia with per-cell neural networks and a dynamic food environment to study foraging. Per the snippet, the objective is total organism mass at the end of the simulation. This is a foraging or resource objective, not a geometric one. — [arXiv](https://arxiv.org/html/2612.09488) **[snippet; very recent and unreviewed]**
- "Mass Conservation as an Inductive Bias for Self-Organized Criticality in NCA Reservoirs," arXiv 2606.23115 (2026). — [arXiv](https://arxiv.org/pdf/2606.23115) **[title only; unverified]**
- "Continuous Game of Life: cell emergence and self-organization at the edge of growth," arXiv 2607.27402 (2026). It is a non-neural CA with a finite-resource constraint that caps total mass. — [arXiv](https://arxiv.org/html/2607.27402v2) **[snippet]**

**Learned branching or vascular generation (not NCA)**
- VesselGPT (arXiv 2505.13318, MICCAI 2025) generates vessel geometry autoregressively. — [arXiv](https://arxiv.org/abs/2505.13318v2) **[snippet]**
- "Autoregressive Frontier Expansion: Growing Trees with Graph Machine Learning," arXiv 2609.38506 (2026). It grows branching trees by conditioning on the intermediate structure. — [arXiv](https://arxiv.org/pdf/2609.38506) **[snippet; the search tool flagged the ID as unusual, so verify it]**
- A hand-coded (non-learned) cerebrovascular arborization model optimizes path and wire length in a settling phase. — [PMC9290769](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9290769/)

**Fractal / dendritic / DLA**
- The search found classic hand-coded CA and DLA models of electrodeposition and nanodendrites, plus neurite-outgrowth models where diffusion-limited chemoattractant gives DLA-like trees. None is learned. — [PRE 73, 011606](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.73.011606); [Luczak DLA neuron trees](https://people.uleth.ca/~luczak/papers/Luczak_DLA.pdf)
- A neural-network-driven CA for fungal morphology uses light as a control signal. It is graphics-oriented and has no area objective. — [arXiv 2409.05171](https://arxiv.org/html/2409.05171) **[snippet]**

### Inferences
- In all the recent NCA work I checked, I found no paper with a learned local growth rule whose loss is surface area or perimeter versus volume, fractal dimension, space-filling, a transport, diffusion or flux functional, or light or nutrient capture. A "learned growth rule for fractal or exchange-maximizing structures" appears to be an open niche as of Dec 2026, subject to the gaps below.
- The nearest neighbours a reviewer would raise are these:
  1. Basanta et al. 2008 (S/V target, evolved CA).
  2. Xiang & Wang 2026 (NCA-grown functional microstructures).
  3. MaCE, Flow-Lenia and arXiv 2612.09488 (mass conservation and resource budgets in neural CA).
  4. Sudhakaran 2021 and Horibe 2021 (functional 3D NCA, still target-matching or locomotion).
  5. Hartl et al. 2026 (NCA size and scale control).
  6. Corucci 2016/2017 (evolved branching plant-like soft robots for phototropism).
- A mass-conserving formulation such as MaCE would be a natural way to impose the "volume budget" in an S/V objective, and it gives a citable precedent for resource-limited NCA.

### Gaps
- I did not search or verify the following named items in this session: DyNCA (Pajouheshgar et al., CVPR 2023, dynamic texture), mesh/graph NCA (e.g. Mesh NCA, SIGGRAPH 2024; E(n)-equivariant graph NCA), "Growing Steerable NCA" (Randazzo et al., ALIFE 2023), physics-simulation NCA, "Hungry NCA" or other energy-budget NCA by those names, NCA for airway or vascular segmentation versus generation, and NCA for crack growth. From background knowledge, DyNCA, Mesh NCA and Steerable NCA are texture, shape or steering objectives, not geometric or transport ones, but this needs verification.
- I found no evidence that "Hungry NCA" or "NCA with limited resources" exist as titled papers. The closest found were MaCE and arXiv 2612.09488.
- Venue sweeps of ALIFE, GECCO, NeurIPS and ICLR workshop proceedings for 2023–2026, and of the Sakana, Distill and Google blogs, were not done page by page because of the tool budget. The keyword searches would likely surface any arXiv versions, but workshop-only papers may be missed.
- I did not find NCA topology-optimization papers. The searches returned only classical hybrid-CA topology optimization and neural reparameterization (NITO, NSTO), which are not local growth rules.
