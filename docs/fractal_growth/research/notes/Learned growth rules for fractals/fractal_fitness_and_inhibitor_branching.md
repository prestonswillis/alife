# Fractal-Dimension / Complexity Fitness for CA & Generative Systems, and Inhibitor-Driven Branching Models (with Learned-Rule Variants)

Search date: 2026-12-13. "UNVERIFIED" = from background knowledge or secondhand snippet, not confirmed against a primary source during this session.

## (A1) Has fractal (box-counting) dimension been used as a fitness / training objective for evolved CA or generative systems?

### Takeaway
Yes for generative systems, but not for CA. Box-counting dimension has been used as an evolutionary fitness for IFS fractals (Akter et al., Evo* 2022) and for GP-evolved art (den Heijer & Eiben 2010, targeting D ≈ 1.35). I found no paper that uses fractal dimension as the fitness or loss for a CA, NCA, Lenia or Flow-Lenia rule. CA/ALife searches score complexity with other measures instead (compression, entropy, avalanche power laws, VLM embeddings).

### Cited Findings
- **Akter, Young, Birch, Chatwin (Univ. Sussex), "Implementing an Evolutionary Algorithm to Optimise Fractal Patterns and Investigate its Possible Contribution to the Design of Engineering Systems," Evo* 2022 Late-Breaking Abstracts (arXiv 2208.00555, pp. 9–12).** A GA population encodes IFS coefficient matrices ("EA-IFS"). After comparing several fractal-dimension methods, the authors use box-counting dimension as the fitness cost, aiming to reproduce a Barnsley fern. Initial runs "successfully produced the fractal structure of the Barnsley fern," and extending to 3D is future work. The generator is an IFS, not a CA, and the work is short and preliminary. — [arXiv 2208.00555](https://arxiv.org/pdf/2208.00555); [Sussex repository record](https://sussex.figshare.com/articles/conference_contribution/Implementing_an_evolutionary_algorithm_to_optimise_fractal_patterns_and_investigate_its_possible_contribution_to_the_design_of_engineering_systems/23488241)
- The same Evo* 2022 LBA volume also has "Evolving Artificial Spin Ice Geometries Towards Computing Specific Functions" (Penty & Tufte), a material-computation evolution paper that uses no fractal fitness. — [arXiv 2208.00555](https://arxiv.org/pdf/2208.00555)
- **den Heijer & Eiben, "Comparing aesthetic measures for evolutionary art."** Unsupervised GP evolutionary art (the "Arabitat" system) with four alternative fitness functions. One is a fractal-dimension measure, M(I) = max(0, 1 − |1.35 − d(I)|), with d computed by box-counting. It is based on human-preference findings that peak near D ≈ 1.35 (their ref [16], presumably Spehar et al.). Only images with 1.1 < D < 1.6 score positive. Each measure produces a distinct visual "style", and some measures are inflexible. Venue: EvoApplications/EvoMUSART 2010, LNCS 6025 (venue UNVERIFIED; the PDF text was read). — [PDF](https://auzflodykqpwhwkadtpq.supabase.co/storage/v1/object/public/library-files/comparing-aesthetic-measures-for-evolutionary-art/document.pdf)
- A later complexity-measure study concluded "fractal dimension alone cannot account for judgements of beauty" (search snippet; exact paper not confirmed, likely McCormack/Monash SensiLab). — [ar5iv 2102.02332](https://ar5iv.labs.arxiv.org/html/2102.02332)
- Fractal evolution is mostly human-in-the-loop, because a fitness for "aesthetic fractal" is ill-defined (Ashlock-style Mandelbrot search uses designed fitness functions). — [ResearchGate: Evolutionary computation to search Mandelbrot sets](https://www.researchgate.net/publication/230855635_Evolutionary_computation_to_search_Mandelbrot_sets_for_aesthetic_images); [Springer GPEM 2022 article](https://link.springer.com/article/10.1007/s10710-022-09429-9)
- **Classic evolved-CA fitness functions** do not use fractal dimension. Examples: bounding-box growth of a "primordial soup" plus glider rewards (Complex Systems 17-3), attractor size, and slow-growth/senescence art fitness (Ashlock & Tsang), along with the Mitchell/Crutchfield density-classification line. — [Complex Systems 17-3-2](https://wpmedia.wolfram.com/sites/13/2018/02/17-3-2.pdf); [Springer 1D CA](https://link.springer.com/content/pdf/10.1007/3-540-46043-8_80.pdf); [Mitchell et al. adap-org/9303003](https://arxiv.org/pdf/adap-org/9303003)
- **Lenia / Flow-Lenia search metrics:** Leniabreeder (Faldor & Cully 2024, QD) uses hand-designed unsupervised fitness/descriptors. The Flow-Lenia curiosity-driven "AI scientist" (2025) uses compression complexity and multi-scale entropy. ASAL (Kumar et al. 2024) uses foundation-model embeddings for target, open-endedness and illumination search. None uses fractal dimension, judging by abstracts/snippets. — [arXiv 2406.04235](https://arxiv.org/html/2406.04235v1); [arXiv 2505.15998](https://arxiv.org/html/2505.15998v3); [arXiv 2412.17799](https://arxiv.org/html/2412.17799v2); [arXiv 2506.02990](https://arxiv.org/html/2506.02990v1)

### Inferences
- Box-counting has only been used as a scalar fitness for gradient-free evolution of compact parametric generators (IFS, GP expressions). Using it as an objective for a local growth rule (CA/NCA) seems to be an open niche.
- The 1.35 target in the aesthetics literature is a human-preference value, not a biological one. Branching-morphogenesis targets would need domain values (e.g., DLA ≈ 1.71 in 2D; vascular/bacterial values vary).

### Gaps
- I did not exhaustively check GECCO/ALIFE proceedings for "box-counting fitness" combined with a CA. Absence is based on roughly six searches.
- The exact Spehar et al. citation and the den Heijer & Eiben venue are unverified.

## (A2) Pontes-Filho et al. evolved critical NCA and other criticality NCA work

### Takeaway
Pontes-Filho, Nichele & Lepperød (ALIFE 2025, arXiv 2508.02218) evolve a deterministic 1D NCA with an evolution strategy to produce power-law avalanche distributions (size, duration, area), then use it as a reservoir. Criticality is the objective, and fractal dimension is discussed only by analogy and not measured.

### Cited Findings
- "Reservoir Computing with Evolved Critical Neural Cellular Automata," Pontes-Filho, Nichele, Lepperød, arXiv 2508.02218 (Aug 2025), ALIFE 2025. An evolution strategy optimizes the NCA toward criticality, judged by power-law avalanche distributions. The NCA is tested on 5-bit memory and image-classification ReCA benchmarks. It moves from the authors' earlier stochastic 1D CA, which was ineffective for reservoir computing, to a deterministic NCA. Robustness to extreme initial conditions suggests self-organized criticality, and the paper compares critical activity across scales to "a fractal in the space dimension". — [arXiv 2508.02218](https://arxiv.org/html/2508.02218v2); [Simula page](https://www.simula.no/research/reservoir-computing-evolved-critical-neural-cellular-automata)
- Predecessor: EvoDynamic framework (Pontes-Filho et al.), which evolves generally represented dynamical systems toward criticality. — [OsloMet ODA](https://oda.oslomet.no/oda-xmlui/handle/10642/9801); [Springer: neuro-inspired general framework for evolution of stochastic dynamical systems](https://www.springerprofessional.de/a-neuro-inspired-general-framework-for-the-evolution-of-stochast/18075284)
- Jain, Reimers, Nichele, "Self-Replicating Neural Cellular Automata: Quantifying Emergent Phenotypic and Genotypic Diversity in an Open-Ended Substrate," arXiv 2609.19902 (Sep 2026). Its metrics are cell-type frequency, entropy, cell variance and weight-hash genotype colouring. The abstract does not mention fractal dimension, although one search snippet claimed it is listed among complexity measures (conflict; UNVERIFIED). — [arXiv 2609.19902](https://arxiv.org/pdf/2609.19902)
- Background: a forest-landscape CA that self-organizes toward criticality reproduces a natural fractal pattern (D ≈ 1.65), and Wolfram's rule-90-type pattern has D = log3/log2 ≈ 1.585. — [USDA Treesearch 13796](https://research.fs.usda.gov/download/treesearch/13796.pdf); [Wolfram 1983](https://content.wolfram.com/sw-publications/academic/1983/cellular-automata.pdf)

### Inferences
- Criticality/power-law objectives are the closest existing "scale-free" objective for NCA. Fractal dimension of the grown morphology is a different quantity (spatial geometry vs. activity statistics), and no one appears to have optimized it.

### Gaps
- I found no 2D/3D NCA work optimizing for or reporting avalanche statistics together with spatial fractal dimension.

## (A3) Neural networks that "learn fractals" (IFS learning, fractal pretraining) — not growth rules

### Takeaway
"Learning fractals" in deep learning means fitting IFS parameters (Tu et al. 2023) or sampling IFS fractals as synthetic pretraining data (FractalDB, Anderson & Farrell 2022). These are global contraction-map generators, not local growth rules, and they have no branching mechanism.

### Cited Findings
- **Tu, Chen, Carlyn, Chao, "Learning Fractals by Gradient Descent," AAAI 2023, 37(2):2456–2464, DOI 10.1609/aaai.v37i2.25342; arXiv 2303.12722.** An inverse problem: given a target image (not necessarily a fractal), find IFS parameters that reproduce it. The IFS is treated as a special recurrent network so the parameters can be learned by gradient descent. — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/25342); [arXiv](https://www.arxiv.org/abs/2303.12722)
- Tu et al. cite Anderson & Farrell (2022) among works that pretrain on randomly sampled fractal images. — [arXiv 2303.12722 PDF](https://www.arxiv.org/pdf/2303.12722)
- UNVERIFIED (background knowledge): Anderson & Farrell, "Improving Fractal Pre-training," WACV 2022, arXiv 2110.03091. It adds a σ-factor to sample IFS codes, uses renderings with colour and backgrounds, and learns IFS parameters via a differentiable renderer. Also Kataoka et al., "Pre-training without Natural Images" (FractalDB), ACCV 2020 / IJCV.

### Inferences
- The Tu et al. differentiable IFS renderer shows image-matching losses can recover fractal generators, but its loss is pixel/feature matching, not a fractal-dimension loss.

### Gaps
- The Anderson & Farrell and FractalDB details were not verified this session.

## (A4) Differentiable / soft box-counting and fractal-dimension losses in deep learning

### Takeaway
Several segmentation papers (2024–2026) use box-counting as a loss or auxiliary target, including differentiable box-counting modules. None of them is applied to CA/NCA growth, but they are ready-made templates for a "fractal-dimension loss" on NCA outputs.

### Cited Findings
- **Vascular segmentation of functional ultrasound (arXiv 2410.22365, 2024).** Loss = cross-entropy + weighted box-count term comparing predicted vs. ground-truth mask box counts at power-of-two box sizes. — [arXiv 2410.22365](https://arxiv.org/pdf/2410.22365)
- **Fractal feature maps for tubular structures (arXiv 2407.14754, 2024).** Pixel-level sliding-window fractal dimension maps are used as extra input and as a loss weight. — [arXiv 2407.14754](https://arxiv.org/html/2407.14754v1)
- **MSSSeg (arXiv 2512.23997, Dec 2025).** A Differentiable Box-Counting module extracts multi-scale structural complexity from masks and depth maps. A scalar box-counting slope variant underperforms a multi-dimensional signature (mIoU 22.8 on COCO-Stuff-27). — [arXiv 2512.23997](https://arxiv.org/pdf/2512.23997)
- **ConvNeXt-FD (arXiv 2605.22002, May 2026).** Dice loss + λ·MSE between a predicted fractal-dimension map and a ground-truth map computed by differential box-counting (auxiliary decoder). — [arXiv 2605.22002](https://arxiv.org/html/2605.22002)
- arXiv 2512.02198 (2025) notes fractal geometry has had "limited attention" in deep learning, especially differential box-counting extensions. — [arXiv 2512.02198](https://arxiv.org/pdf/2512.02198)

### Inferences
- A soft box-count can be made differentiable with max-pooling occupancy at dyadic scales plus a sigmoid threshold, followed by a least-squares log-log slope. The 2410.22365 and MSSSeg designs suggest this works as a gradient signal. Whether it gives useful gradients for long-horizon NCA rollouts is untested in the literature I found.

### Gaps
- I did not verify the exact soft-thresholding formulation in each paper (abstract/snippet level only).

## (A5) Any NCA paper reporting fractal dimension of grown patterns?

### Takeaway
I found none. Searches combining NCA/"growing neural cellular automata" with fractal/box-counting returned only non-neural CA analyses.

### Cited Findings
- "Revealing Latent Self-Similarity in Cellular Automata via Recursive Gradient Profiling" (arXiv 2601.17361, 2026) applies Shift Differential Box Counting to grayscale CA outputs. It notes box-counting suits outlines and branching structures (neurons, trees). This is a CA analysis paper, not NCA training. — [arXiv 2601.17361](https://arxiv.org/html/2601.17361)
- The urban-growth CA literature uses fractal dimension to describe how a grown pattern fills space (non-neural CA). — [ResearchGate: Urban Growth Simulation Through CA](https://www.researchgate.net/publication/254415046_Urban_Growth_Simulation_Through_Cellular_Automata_A_Way_to_Explore_the_Fractal_Nature_of_Cities)
- Recent NCA growth papers (e.g., arXiv 2607.15726 on developmental dynamics of growing NCA; Mixtures of NCA arXiv 2506.20486) do not mention fractal dimension in their abstracts. — [arXiv 2607.15726](https://arxiv.org/pdf/2607.15726); [arXiv 2506.20486](https://arxiv.org/pdf/2506.20486)

### Inferences
- Measuring D of NCA-grown branching morphologies, or training for it, appears to be unclaimed territory as of Dec 2026, with moderate confidence given limited search depth.

### Gaps
- Full texts of NCA papers were not scanned. A paper could report D in its body without mentioning it in the abstract.

## (B1) Inhibitor / activator–inhibitor branching models (mechanism baselines)

### Takeaway
There are four main mechanism families. (i) Self-generated diffusible inhibitor with directed growth: Lakatos 2018 sVEGFR1, Meinhardt 1976. (ii) Turing (Schnakenberg-type) ligand–receptor branching in the lung: Menshykau/Iber 2012/2014, Guo et al. 2014. (iii) Statistical tip rules where termination is triggered by proximity: Hannezo 2017 BARW. (iv) Laplacian growth instability: Mullins–Sekerka, Ben-Jacob dense branching morphology. Their parameters are hand-set or fit by comparing to data. None learns its rule.

### Cited Findings
- **Lakatos, Somfai, Méhes, Czirók (2018), "Soluble VEGFR1 signaling guides vascular patterns into dense branching morphologies," J Theor Biol 456:261–278, DOI 10.1016/j.jtbi.2018.08.005.** Reaction-diffusion models show that a diffusing inhibitor (sVEGFR1) secreted by the growing structure produces dense branching when the activator drives directed growth. Too little inhibitor gives compact growth, and too much blocks expansion and stabilizes existing structures. The model was compared with time-resolved endothelial sprouting in fibrin gels. VEGFR1-blocking antibodies increased sprout density without changing expansion speed. This is the closest biological analogue to "self-generated inhibitor field → branching." — [PMC6292526](https://pmc.ncbi.nlm.nih.gov/articles/PMC6292526); [PubMed 30086288](https://www.pubmed.gov/30086288/)
- **Menshykau, Kraemer, Iber (2012), PLoS Comput Biol 8(2):e1002377.** Reported FGF10/SHH/receptor interactions form a Schnakenberg-type Turing mechanism that reproduces wild-type and mutant lung branching. Fast growth gives lateral branching and slow growth favours bifurcation. — [PMC3280966](https://pmc.ncbi.nlm.nih.gov/articles/PMC3280966); [doi](https://doi.org/10.1371/JOURNAL.PCBI.1002377)
- **Menshykau et al. (2014), Development 141(23):4526.** Geometry alone does not support bifurcating outgrowth, and the Turing mechanism alone is not robust to noisy initial conditions, so the two act together. It also states that others (Guo et al. 2014) showed FGF10-dependent Turing mechanisms can support branch outgrowth in simplified geometry. — [Development PDF](https://cob.silverchair.com/dev/article-pdf/141/23/4526/1480156/dev116202.pdf)
- Iber review (2020/21, "The Control of Lung Branching Morphogenesis"): only the Turing mechanism quantitatively recapitulates lung branching in wild-type and perturbed signalling. — [arXiv 2012.12127](https://arxiv.org/pdf/2012.12127)
- Xu, Sun, Zhao (2017, PLoS ONE) analyse Turing instability in the Guo et al. lung branching model. — [PMC5380321](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5380321/)
- UNVERIFIED: Guo, Chen, Garfinkel et al. (2014), "Branching patterns emerge in a mathematical model of the dynamics of lung development," J Physiol 592(2):313–324. It is an activator–inhibitor (FGF10/SHH-type) model producing branching in 2D (known only secondhand via the citations above).
- **Hannezo et al. (2017), "A Unifying Theory of Branching Morphogenesis," Cell 171(1):242–255, DOI 10.1016/j.cell.2017.08.026.** A branching-and-annihilating random walk (BARW): tips branch stochastically, explore randomly, and become inactive near other ducts. It explains mouse mammary gland, kidney and human prostate statistics. It casts branching as a self-organized process from a simple, generic rule, not a genetic script. — [PMC5610190](https://pmc.ncbi.nlm.nih.gov/articles/PMC5610190); [Gurdon](https://www.gurdon.cam.ac.uk/publications/hannezo-e-et-al-2017-a-unifying-theory-of-branching-morphogenesis-cell-171-242-255-doi-10-1016-j-cell-2017-08-026/)
- UNVERIFIED (background knowledge, not fetched): Meinhardt H. (1976), "Morphogenesis of lines and nets," Differentiation 6:117–123. Activator–inhibitor plus a substrate-depletion/differentiation trail yields net-like branching (leaf venation, tracheae). Mullins & Sekerka (1963/64, J Appl Phys) give the morphological instability of a growing interface, the root of DLA-like fingering. Ben-Jacob et al. (e.g., Nature 1994 "Generic modelling of cooperative growth patterns in bacterial colonies"; Ben-Jacob & Garik 1990 Nature "The formation of patterns in non-equilibrium growth" on dense branching morphology) show nutrient-diffusion-limited plus chemorepulsion/inhibitor (communicating walkers) models producing DBM with fractal-like envelopes.
- Hagiwara Turing branching: no source found (gap).

### Inferences
- For an NCA analogue, Lakatos (inhibitor secreted by the structure itself) and Hannezo (proximity-induced tip termination) are the cleanest mechanism baselines. A learned rule that rediscovers "emit inhibitor, grow up the activator gradient, stop near inhibitor" could be compared directly against them.

### Gaps
- Meinhardt 1976, Mullins–Sekerka, Ben-Jacob, Guo 2014 and "Hagiwara" were not verified against primary sources this session.

## (B2) Branching / Turing / morphogenesis models that learn rules or infer parameters

### Takeaway
Learning in this area is mostly (i) NCA trained on reaction-diffusion data or textures (Richardson et al. 2024; Mordvintsev et al. 2021) and (ii) inverse parameter inference for fixed RD models (PINNs, learned regressors, optimal control). I found no work that learns a branching rule (inhibitor-driven or otherwise) from branching data or from a fractal/morphology objective.

### Cited Findings
- **Richardson, Antal, Blythe, Schumacher, "Learning spatio-temporal patterns with Neural Cellular Automata," PLoS Comput Biol 20(4) (Apr 2024); arXiv 2310.14809.** NCA trained on Gray-Scott reaction-diffusion time series learn Turing spot/stripe patterns and generalize beyond the training initial conditions. They also learn to morph through image sequences, capturing transient and stable structure. — [arXiv 2310.14809](https://arxiv.org/html/2310.14809v2); [RePEc PLoS CB](https://ideas.repec.org/a/plo/pcbi00/1011589.html)
- **Mordvintsev, Randazzo, Niklasson (2021), "Differentiable Programming of Reaction-Diffusion Patterns," arXiv 2107.06862.** RD is a variant of NCA, and RD rules are optimized end-to-end with task-specific differentiable losses (textures). — [arXiv 2107.06862](https://www.arxiv.org/pdf/2107.06862)
- UNVERIFIED: Mordvintsev & Niklasson, "μNCA: Texture Generation with Ultra-Compact Neural Cellular Automata," arXiv 2111.13545 (2021).
- **Schnörr & Schnörr, "Learning system parameters from Turing patterns,"** Machine Learning (Springer, 2023); arXiv 2108.08542. Learned predictors (trained on simulated diffusion-driven-instability patterns) and an optimal-control approach estimate Gierer–Meinhardt parameters from patterns. — [arXiv 2108.08542](https://arxiv.org/pdf/2108.08542); [Springer](https://link.springer.com/article/10.1007/s10994-023-06334-9)
- **Kho et al., "Design of Turing Systems with Physics-Informed Neural Networks"** (arXiv 2211.13464, 2022): PINN inverse parameter inference on Gray-Scott Turing patterns. — [arXiv 2211.13464](https://arxiv.org/pdf/2211.13464)
- Parameter identification in reaction-diffusion-chemotaxis systems from single Turing-pattern amplitudes (arXiv 2509.07458, 2025) finds parameters are recoverable only up to scale unless extra information (domain size, one measured parameter) is given. — [arXiv 2509.07458](https://arxiv.org/pdf/2509.07458)
- Turing-pattern inverse design for engineering microchannel flow networks (topology optimization with anisotropic RD) is design-oriented, not biological. — [Springer SMO 2020](https://link.springer.com/article/10.1007/s00158-020-02580-w); [arXiv 1911.05832](https://arxiv.org/pdf/1911.05832v1)
- Goal-guided NCA (arXiv 2205.06806) and locally adaptive CA for goal-oriented self-organization (arXiv 2306.07067) learn local rules toward objectives, but not branching or fractal targets. — [arXiv 2205.06806](https://arxiv.org/pdf/2205.06806); [arXiv 2306.07067](https://arxiv.org/pdf/2306.07067)

### Inferences
- The combination "learned/evolved local rule + self-generated inhibitor field + fractal-dimension or branching-statistics objective" is not covered by any work I found. The nearest neighbours are Richardson 2024 (NCA learns RD from data), Mordvintsev 2021 (differentiable RD with objective losses) and Pontes-Filho 2025 (ES for a scale-free objective in NCA).
- Lakatos 2018 and Hannezo 2017 give quantitative targets (sprout density vs. inhibitor level; branch-length/termination statistics) that could act as data-driven objectives for a learned rule.

### Gaps
- I did not find "differentiable morphogenesis" papers by Deshpande or Stephan, or "morphogenesis by optimization", specifically. They may exist (e.g., JAX-based differentiable cell simulators for morphogenesis) but were not located within the search budget. Likewise, I found no ES-tuned reaction-diffusion branching model.
