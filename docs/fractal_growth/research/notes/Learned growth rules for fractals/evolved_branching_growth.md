# Learned/Evolved Local Growth Rules for Branching and Fractal Structures

Scope note: about 15 searches and fetches, done in Dec 2026. Most claims below come from search-result abstracts and snippets, not full texts. Items marked **[UNVERIFIED]** come from memory or from a snippet I could not confirm. Labels: **LEARNED** = the growth rule or its parameters are found by evolution, RL or gradient descent. **HAND** = a hand-designed rule. **PARAM-FIT** = a hand-designed rule whose parameters are tuned by optimization.

Overall picture: evolving local growth rules against a *geometric or physical* fitness (light, nutrients, energy) is an established line of work for **plants (L-systems)** and **roots (FSPM + MOEA)**. It is thin or missing for **DLA, lightning, leaf venation, vascular networks and coral**. In those areas the classic models (Kaandorp, Runions space colonization, Cuntz minimum-spanning-tree, Ronellenfitsch and Katifori) are hand-designed. Modern learned developmental systems (NCA, HyperNCA, NDP) almost always use target-matching or task-reward fitness, and they don't report fractal dimension.

## 1. Evolved L-systems / virtual plants with light-capture or resource fitness

### Takeaway
This is the richest area. Niklas (1980s, hand-coded adaptive walks), Jacob (1994–96), Ochoa (1998), Ebner (2003–2006) and Bornhofen & Lattaud (2007–2011) all evolved plant-growth genotypes, usually L-systems, against light-interception or resource fitness. A key result: plants evolved under competition for light grow tall (an arms race), while plants evaluated in isolation become bushy.

### Cited Findings
- **Niklas, "Computer-Simulated Plant Evolution," Scientific American, March 1986** (doi:10.1038/scientificamerican0386-78). Shows that a desktop computer can re-create the major trends in plant evolution. LEARNED in the sense of simulated adaptive walks over branching parameters, though the morphospace is hand-built. — [SciAm](https://www.scientificamerican.com/article/computer-simulated-plant-evolution/)
- **Niklas & Kerchner (Paleobiology, "Mechanical and photosynthetic constraints on the evolution of plant shape").** Their model computes the photosynthetic efficiency (I) of any plant shape and the stress from the total moment arm (M). I and I/M are maximized by overtopped (treelike) and planated (frondlike) branching. This is a geometric/physical fitness. — [Cambridge](https://resolve.cambridge.org/core/journals/paleobiology/article/mechanical-and-photosynthetic-constraints-on-the-evolution-of-plant-shape/91EA3AE02179A94651084E3B1BE207F8)
- When Niklas favored plants that could gather light, the plants evolved non-overlapping horizontal branches. — [PBS Evolution library](https://www.pbs.org/wgbh/evolution/library/01/2/l_012_01.html)
- **Jacob, "Genetic L-system Programming" (PPSN 1994) and "Evolution programs evolved" (PPSN 1996).** Uses genetic programming over L-system productions to evolve plant structures. LEARNED (the rule set itself is evolved). Fitness details are not verified here. — [Jacob GLP PDF](https://cspages.ucalgary.ca/~cjacob/Publications/GeneticLSystemProgramming.pdf); [PPSN-96 PDF](https://cspages.ucalgary.ca/~cjacob/Publications/PPSN-96-EvolutionPrograms.pdf)
- **Ochoa, "On Genetic Algorithms and Lindenmayer Systems," PPSN V, LNCS 1498, pp. 335–344 (1998).** A GA evolves 2D L-system plants. The fitness draws on evolutionary hypotheses about the factors that most affected plant evolution (Niklas-style). Interactive selection is also supported. The paper concludes that L-systems are a highly suitable encoding for artificial evolution. LEARNED. — [GP bibliography](https://gpbib.cs.ucl.ac.uk/gp-html/Ochoa_1998_PPSN.html); [PDF](https://www.cs.stir.ac.uk/~goc/papers/GAsandL-systems.pdf). The PDF redirected and I could not read it, so the exact fitness terms (light, phototropism, symmetry, stability) are **[UNVERIFIED]**.
- **Ebner, "Evolution and Growth of Virtual Plants," ECAL 2003**, plus a follow-up in *Genetic Programming and Evolvable Machines* (2006). Plants compete for virtual sunlight, and reproductive success depends on light received and on structural complexity. Competition produces an arms race toward tall plants; plants evolved independently become small and bushy. LEARNED, with geometric/physical fitness. — [GP bib ECAL 2003](https://gpbib.cs.ucl.ac.uk/gp-html/Ebner_2003_ECAL.html); [Ebner PDF](https://stubber.math-inf.uni-greifswald.de/~ebner/resources/uniWu/evoPlantGENP.pdf)
- **Bornhofen & Lattaud (VRIC 2007, GECCO 2008, ALIFE 2008; Bornhofen, Barot & Lattaud, Ecological Modelling 2011).** A functional-structural plant model in which virtual plants capture light (with shadow casting from sky voxels) and assimilate soil minerals. Development is governed by an evolvable genome with an L-system encoding. The 2011 paper notes that an earlier version used a simplified morphology that could not evolve. LEARNED, with light and mineral resource fitness in an ecological, population-level setting. — [VRIC 2007](https://bornhofen.perso.cyu.fr/publications/2007-VRIC-BornhofenLattaud.pdf); [GECCO 2008](https://bornhofen.perso.cyu.fr/publications/2008-GECCO-BornhofenLattaud.pdf); [ALIFE 2008](https://bornhofen.perso.cyu.fr/publications/2008-ALIFE-BornhofenLattaud.pdf); [EcolModel 2011](https://bornhofen.perso.cyu.fr/publications/2011-EcolModel-BornhofenBarotLattaud.pdf)
- **"Towards smart canopies: Algorithmic design of maize canopy architectures that maximize light use efficiency" (arXiv 2512.06064, Dec 2025).** An evolutionary algorithm over maize canopy designs selects for higher PAR interception. This is PARAM-FIT over architecture traits, not a local growth rule. — [arXiv](https://arxiv.org/pdf/2512.06064)
- Prusinkiewicz's group also has a paper titled "artificial evolution of plant forms." I did not open it. — [algorithmicbotany.org](https://www.algorithmicbotany.org/papers/artificial-evolution-of-plant-forms.pdf)

### Inferences
- The light-competition arms race (Ebner) is the clearest example of a *physical* fitness producing qualitatively different branching architectures without any target shape.
- None of these works, as far as the snippets show, reports a fractal dimension for the evolved plants. They report height, bushiness and fitness.

### Gaps
- Exact fitness formulas in Ochoa 1998 and Jacob 1994/96 were not confirmed.
- I found no 2020–2026 work that evolves or learns *local* L-system or NCA growth rules for light capture. This is likely an open niche.
- Hand-designed baselines that use light or resource-driven local rules, such as Palubicki et al. 2009 "Self-organizing tree models" (SIGGRAPH), were not looked up here. **[UNVERIFIED]**

## 2. Evolved or learned DLA / aggregation rules; evolved coral and sponge growth

### Takeaway
I found no paper that evolves or learns DLA-style aggregation rules. Kaandorp's coral accretive-growth models are HAND, physics-based models (diffusion and flow coupling, emergent branching). They have not been coupled to evolution in anything I found. The closest learned coral work is Joel Simon's NEAT-evolved coral growth (2018), an art/ALife project with an energy (light and food) fitness.

### Cited Findings
- **Kaandorp et al. (PLoS Comp Bio / PMC).** A first-principles accretive growth model based on local interactions between polyps. The only species-specific input is average polyp size. It is coupled with diffusion and flow models to test whether gradients of inorganic carbon shape the colony. In the polyp-based version, branching is emergent rather than governed by a branching rule. HAND. — [PMC1634949](https://pmc.ncbi.nlm.nih.gov/articles/PMC1634949); [PMC3542083 / PLoS CB 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3542083); [Kaandorp group page](https://staff.fnwi.uva.nl/j.a.kaandorp/GF2004.html)
- **A 2024 coral model (reported by Quanta, Feb 2025)** reproduces five common coral shapes from five growth variables. HAND. — [Quanta](https://www.quantamagazine.org/the-elegant-math-model-that-could-help-rescue-coral-reefs-20250226/)
- **Joel Simon, "Evolving Alien Corals" (March 2018).**
  - Each genome is a NEAT network plus evolvable global attributes (morphogen and signal decay rates, nutrient diffusion rate).
  - Per-vertex (polyp) inputs: energy, light, food collection, curvature, morphogens, gravity, and reaction-diffusion chemical U.
  - Outputs: growth along the normal (limited by available energy), chemical V, and signal morphogens.
  - Fitness is the total energy produced by the end of growth, with volume limits. A hybrid score is sqrt(fitness × novelty), where novelty uses D2/A2 shape histograms. Novelty search was about 5% better than plain NEAT at 8000 evaluations.
  - Outputs are described as flat shapes under high light and fan shapes, not as fractal.
  - LEARNED local rule with physical/resource fitness. This is the closest direct analogue to the target question. — [joelsimon.net/corals](https://www.joelsimon.net/corals); code: [github.com/Sloth6/coral-growth](https://github.com/Sloth6/coral-growth)
- **ColonyEvolver (J. Lopez-Biagi).** Uses genetic programming to "grow shapes" and generate random growth rules for coral- and plant-like forms. Many random rules give boring shapes, such as a vertical line. A hobby/art project; LEARNED or random search. — [ColonyEvolver](https://jlopezbi.github.io/ColonyEvolver/page3); [blog](https://jlopezbi.github.io/blog/more-randomly-generated-growth-rules)
- **CA-DLA.** A hand-designed CA version of DLA with dissociation exists (arXiv 1504.04127). HAND. — [arXiv](https://arxiv.org/pdf/1504.04127)
- **Evolving CA in general (Mitchell, Hraber, Crutchfield).** GAs evolved CA rules for density classification and never matched the hand-designed GKL rule (about 0.98). These are computational tasks, not growth. — [arXiv adap-org/9303003](https://arxiv.org/pdf/adap-org/9303003)
- A Yale fractals course page describes using a GA over CA rules for "fractal evolution" (educational). — [Yale CAGA](https://gauss.math.yale.edu/public_html/People/frame/Fractals/CA/GA/CAGA/CAGA.html)

### Inferences
- Evolving or learning a DLA-like local attachment rule with fitness = surface area, flux capture or fractal dimension appears to be an **unoccupied niche** in the peer-reviewed literature.

### Gaps
- No learned DLA, lightning or dielectric-breakdown rule found.
- Kaandorp-style models coupled to evolution: none found.
- Sponge growth was not specifically searched.

## 3. Evolved or learned root architecture for nutrient uptake; RL for plant growth

### Takeaway
Root architecture models coupled to evolutionary optimization exist (SimRoot + Borg MOEA, 2022; TARSIERS). They PARAM-FIT a hand-designed functional-structural model against physical objectives (uptake, carbon cost) and find no single optimum. RL for plant growth exists mainly as *external control*: GrowSpace moves a light over a space-colonization plant. These are not learned intrinsic growth rules.

### Cited Findings
- **Rangarajan, Hadka, Reed & Lynch, "Multi-objective optimization of root phenotypes for nutrient capture using evolutionary algorithms," The Plant Journal, 2022.**
  - Couples the 3D FSPM SimRoot to the Borg MOEA, with objectives of nutrient uptake, biomass and root carbon cost.
  - Trade-offs dominate, and the best phenotypes differ for mobile vs. immobile nutrients and for maize vs. bean.
  - There is no single optimal phenotype; multiple co-optimal phenotypes exist.
  - PARAM-FIT (architectural phenotype parameters), with physical/resource fitness.
  - — [PMC9544003](https://pmc.ncbi.nlm.nih.gov/articles/PMC9544003); [PSU Roots Lab summary](https://plantscience.psu.edu/research/labs/roots/publications/overviews/multi-objective-optimization-of-root-phenotypes-for-nutrient-acquisition-using-evolutionary-algorithms)
- **TARSIERS** (perennial plants on shallow soils). A dynamic structural root model combined with an evolutionary algorithm. Two fitness criteria were used: finding wet cracks in the underlying rock, and maximizing above-ground biomass. Different rooting strategies evolved under each. PARAM-FIT/LEARNED with physical fitness. — [PubMed 24651371 / PMC4156118](https://pmc.ncbi.nlm.nih.gov/articles/PMC4156118). **[Exact citation and year UNVERIFIED]**
- **Maize nitrate capture.** A related simulation found that optimal axial root angles vary with soil and precipitation regime. — [PMC4998975](https://pmc.ncbi.nlm.nih.gov/articles/PMC4998975)
- **GrowSpace (Hitti et al., arXiv 2110.08307, 2021; Gym environment).**
  - An RL agent moves and focuses a light to steer branching of a plant whose back end is the **Space Colonization Algorithm**.
  - The reward is based on distance to a target or shape, so it is target-matching.
  - The authors call sequential control of branching a hard challenge for RL.
  - The growth rule itself is HAND; only the controller is LEARNED.
  - — [arXiv](https://arxiv.org/pdf/2110.08307); [GitHub](https://github.com/YasmeenVH/growspace)
- **Nasti et al., Scientific Reports 2024.** An RL/MDP model of climbing-plant "searcher shoots" that explores whether mass distribution along the stem is efficient. Partly learned, with mechanics-based reward. — [HAL PDF](https://hal.inrae.fr/hal-04685621/file/Nasti_etal_Scientific_Reports_2024_14_1.pdf)

### Inferences
- In roots, "evolution" mostly means MOEA over FSPM parameters. Nobody seems to evolve the local tip rules themselves (for example a neural tip controller sensing nutrient gradients) and report fractal or branching statistics. That would be the natural learned analogue.

### Gaps
- No deep-RL work where each root or shoot apex is an agent with a shared policy and uptake reward. I searched once without finding one, so this may still exist.

## 4. Learned/evolved vascular or neural arbor growth rules optimizing wiring cost

### Takeaway
Wiring-cost dendrite models are HAND baselines. Cuntz et al.'s minimum-spanning-tree rule balances total wire length against path length to the root. GA work on dendrites (Rust & Adams, Herts) evolves developmental-rule parameters, but mostly against a *target neuron* rather than wiring cost. Vascular networks come from local adaptive rules (Ronellenfitsch & Katifori 2016) or constrained constructive optimization. I found no learned or NCA vascular growth rule.

### Cited Findings
- **Cuntz, Forstner, Borst, Häusser, "One rule to grow them all," PLoS Comp Bio 2010.** A greedy MST-like growth minimizing total wiring plus root path length. A balancing factor sets electrotonic compartmentalization. HAND baseline. — [PMC2905512](https://pmc.ncbi.nlm.nih.gov/articles/PMC2905512) **[pairing of this PMC ID with the title UNVERIFIED]**
- **Cuntz et al., "The morphological identity of insect dendrites," PLoS CB 2008.** A single branching rule yields dendrites virtually indistinguishable from real ones. HAND. — [PMC2588660](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2588660/)
- **Rust & Adams (Univ. Hertfordshire, ~1999–2000), "Developmental evolution of dendritic morphology in a multi-compartmental neuron model."**
  - A GA tunes parameters of a 3D dendrite growth model with branching and pruning rules.
  - Morphologies are compared against a target biological neuron, in one version by visual comparison.
  - PARAM-FIT with target-matching fitness.
  - — [UHRA 230 PDF](https://uhra.herts.ac.uk/id/eprint/230/1/900915.pdf); [UHRA handle](https://uhra.herts.ac.uk/handle/2299/7156)
- **GA-optimized L-system neuron morphologies** evaluated with electrophysiological simulation; the results resemble real neurons. Partly functional fitness. — [Neuroinformatics s12021-016-9309-6](https://link.springer.com/10.1007/s12021-016-9309-6)
- **GAs (steady-state GA) for degree/radius-constrained minimum spanning trees of cortical interneurons.** The ssGA performed significantly better than alternatives. These are optimization solvers for wiring cost, not growth rules. — [PMC2916857](https://pmc.ncbi.nlm.nih.gov/articles/PMC2916857)
- **NeuroTS (BBP)** implements a space-colonization variant for astrocyte and neuron growth (kill/influence distances). HAND. — [NeuroTS docs](https://neurots.readthedocs.io/en/3.7.0/generated/neurots.astrocyte.space_colonization.html)
- **Ronellenfitsch & Katifori, PRL 117, 138301 (2016).** Coupling tissue growth to local network-adaptation dynamics drives the system toward a much better global optimum. Local rules settle into local optima of the objective. HAND/physical. — [APS accepted](https://link.aps.org/accepted/10.1103/PhysRevLett.117.138301); [arXiv 1606.00331](https://arxiv.org/pdf/1606.00331v2)
- **Wang, Qin, Fan (arXiv 2409.07824, 2024).** Argue that neither adaptation nor optimization alone generates realistic vascular networks, and propose a hybrid. HAND/optimization. — [arXiv](https://arxiv.org/pdf/2409.07824)
- **Adaptive constrained constructive optimisation for vascularisation.** HAND/optimization. — [PMC7969782](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7969782/)

### Inferences
- Learning a local growth-cone or sprouting rule (NCA- or NDP-style) whose fitness is Cuntz's wiring-cost functional, or a flow/dissipation cost, would be new. I found no prior example.

### Gaps
- I did not search the neuro-evolution literature on "axon guidance evolved" (for example Nolfi/Parisi 1990s growing neural networks with axon growth in 2D) in depth. **[UNVERIFIED: Nolfi, Miglino & Parisi 1994 "Phenotypic plasticity in evolving neural networks" grew branching axons on a 2D plane]**

## 5. Space colonization algorithm (Runions et al.) — learned variants

### Takeaway
Space colonization (Runions et al. 2005 venation; 2007 trees) is HAND. I found no evolutionary or learned *rule* variant. The nearest work is MCMC inverse procedural modeling (Stava et al. 2014), RL control of the light in GrowSpace, engineering parameter tuning, and graph-ML tree growth trained on data.

### Cited Findings
- **Runions, Fuhrer, Lane, Federl, Rolland-Lagan, Prusinkiewicz, "Modeling and visualization of leaf venation patterns," SIGGRAPH 2005.** Venation emerges from interacting auxin-source and vein processes coupled to blade growth. HAND. — [PDF](https://faculty.cc.gatech.edu/~turk/bio_sim/articles/leaf_venation_05.pdf)
- **Runions, Lane, Prusinkiewicz, "Modeling trees with a space colonization algorithm," Eurographics NPH 2007.** Parameters are attraction-point density and radius of influence. HAND. — [PDF](https://www.algorithmicbotany.org/papers/colonization.egwnp2007.pdf)
- **Stava et al., CGF 2014.** Inverse procedural tree modeling: MCMC fits procedural-model parameters to an input tree. PARAM-FIT, target-matching. — [PDF](https://cs.purdue.edu/homes/bbenes/papers/Stava14CGF.pdf)
- **UNBC thesis.** Improved SCA for structural patterns; a parameter is tuned to minimize the variance of member stress/capacity ratio. PARAM-FIT, physical fitness, method unclear. — [PDF](https://unbc.arcabc.ca/_flysystem/repo-bin/2020-08/unbc_59060.pdf)
- **"Autoregressive Frontier Expansion: Growing Trees with Graph Machine Learning" (ICLR 2026).** A GNN predicts per-active-branch bifurcate/terminate decisions to grow 3D botanical trees. This is a LEARNED local growth rule, but trained on data (target-matching). — [ICLR 2026](https://iclr.cc/virtual/2026/10012792)
- **arXiv 2305.05153 (2023).** A situated latent space that locally predicts branch growth from single nodes, generating trees iteratively. LEARNED from data. — [arXiv](https://arxiv.org/pdf/2305.05153v1.pdf)
- GrowSpace uses SCA as its simulator (see section 3). — [arXiv 2110.08307](https://arxiv.org/pdf/2110.08307)

### Gaps
- No GA/ES/RL that evolves SCA's attraction/kill rules against light or space-filling fitness was found.

## 6. Evolved growing graph/network models (NDP, HyperNCA, graph NCA) — are outputs branching or fractal?

### Takeaway
NDP (2023), its follow-ups (2024) and HyperNCA (2022) are LEARNED decentralized growth programs, but they grow **neural-network weight graphs judged by RL task reward**, not spatial morphologies. No branching or fractal geometry is reported. Developmental Graph CA (Waldegrave, Stepney, Trefzer, ALife 2023/2024) evolves growth rules toward target network-motif distributions, which is graph statistics, not geometry.

### Cited Findings
- **Najarro, Sudhakaran, Risi, "Towards Self-Assembling Artificial Neural Networks through Neural Developmental Programs," arXiv 2307.08197 (ALIFE 2023).** A GNN-based NDP grows a policy network through local communication alone. Evolved (CMA-ES) and differentiable variants exist. LEARNED rule; fitness is RL reward. — [arXiv](https://arxiv.org/abs/2307.08197v1); [code](https://github.com/enajx/NDP)
- **Nisioti, Plantec, Montero, Pedersen, Risi, "Growing Artificial Neural Networks for Control: the Role of Neuronal Diversity," arXiv 2405.08510 (2024).** Growth is a stochastic graph-generation process using a GAT, with lateral inhibition and intrinsic states. Inhibition helps maintain neuronal diversity during growth and evolution. LEARNED; fitness is RL reward. — [arXiv](https://arxiv.org/html/2405.08510v1)
- **Plantec et al., "Evolving Self-Assembling Neural Networks: From Spontaneous Activity to Experience-Dependent Learning" (Lifelong NDP), arXiv 2406.09787 (2024).** Graph transformer with plasticity during and after growth. LEARNED. — [arXiv](https://arxiv.org/html/2406.09787v1)
- **Najarro, Sudhakaran, Glanois, Risi, "HyperNCA: Growing Developmental Networks with Neural Cellular Automata," ICLR 2022 workshop, arXiv 2204.11674.** An NCA hypernetwork grows policy weights; it also introduces "metamorphosis networks." LEARNED; fitness is RL reward. — [arXiv](https://arxiv.org/abs/2204.11674v1)
- **Sudhakaran et al., "Growing 3D Artefacts and Functional Machines with NCA," arXiv 2103.08737 (2021).** A 3D NCA (Minecraft) trained to grow target structures. LEARNED; target-matching; not branching-focused. — [arXiv](https://arxiv.org/abs/2103.08737v2)
- **Pajouheshgar et al., "Neural Cellular Automata: From Cells to Pixels," arXiv 2506.22899 (2025).** NCA on grids, voxels and meshes, including morphogenesis from a seed. LEARNED; target-matching. — [arXiv](https://arxiv.org/html/2506.22899v1)
- **Waldegrave, Stepney, Trefzer, Developmental Graph Cellular Automata (ALife 2023; ALife 2024 "motifs").** Evolvable graph growth rules; goal-directed evolution toward motif distributions of real biological networks. LEARNED; graph-statistic target. — [ALife 2024 PDF](https://eprints.whiterose.ac.uk/218914/1/ALife_2024_motifs.pdf); [PhD thesis](https://etheses.whiterose.ac.uk/id/eprint/38431/1/phd_thesis-3.pdf)

### Inferences
- None of these frameworks has been pointed at geometric/physical fitness such as light, flux or wiring. The machinery (local GNN/NCA rules plus ES) is directly reusable for that purpose.

### Gaps
- I did not confirm whether NDP graphs were ever analysed for degree distribution, tree-likeness or fractal dimension; the snippets give no indication.

## 7. Work explicitly measuring fractal dimension of evolved growth outputs

### Takeaway
This is very sparse. The only concrete hit is an Evo* 2022 late-breaking abstract that uses box-counting dimension as the EA fitness for Barnsley-fern-like IFS patterns. One snippet claims an earlier evolutionary plant study used fractal dimension as fitness, but I could not identify it. None of the major learned-growth papers above reports fractal dimension.

### Cited Findings
- **Evo* 2022 Late-Breaking Abstracts (arXiv 2208.00555).** One abstract uses box-counting dimension as the fitness cost for an EA generating Barnsley fern patterns. This is an IFS, not a local growth rule. — [arXiv](https://arxiv.org/pdf/2208.00555)
- A search snippet summarizing the evolved-L-system literature said that fractal dimension of the resulting structures served as the fitness criterion in another evolutionary study. The source was not identified. **[UNVERIFIED]** — appeared alongside [Ebner PDF](https://stubber.math-inf.uni-greifswald.de/~ebner/resources/uniWu/evoPlantGENP.pdf) and [Jacob PPSN-96](https://cspages.ucalgary.ca/~cjacob/Publications/PPSN-96-EvolutionPrograms.pdf)
- Box-counting methodology for growth clusters (hand-designed off-lattice Eden model, 2024). Useful as a measurement reference only. — [arXiv 2406.20011](https://arxiv.org/pdf/2406.20011)

### Inferences
- Reporting fractal dimension (and lacunarity or branching statistics) of evolved or learned growth outputs, especially when the fitness is physical rather than fractal dimension itself, appears to be a genuine gap. Most papers report fitness, height or visual form only.

### Gaps
- I did not systematically search the ALIFE/ECAL/GECCO 2023–2026 proceedings for fractal-dimension reporting. A targeted proceedings search ("box-counting" + "evolved" + "L-system"/"NCA") could still turn up items.
- Lightning, dielectric breakdown and neuron-arbor fractal dimension in learned models: none found.
