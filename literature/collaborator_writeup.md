# Organism Evolution Simulation — Project Overview

**Preston Willis · SMU · pwillis@smu.edu**

---

## Overview

This project investigates how artificial organisms can learn to efficiently distribute energy across cellular environments using evolved neural networks. The simulation combines genetic algorithms, convolutional neural networks (CNNs), and compositional pattern-producing networks (CPPNs) in a GPU-accelerated cellular automata framework, with the goal of studying emergent cooperative behavior under resource constraints.

## Core Mechanism

Organisms are modeled as collections of cells on a 2D grid. Each cell must harvest energy from the local environment, distribute energy to its 3×3 neighborhood, reproduce when its energy exceeds a threshold, and die when energy falls below a survival threshold.

Energy distribution decisions are made by a CNN controller: given the local energy landscape, the network outputs a distribution kernel that determines how energy flows to neighboring cells. Crucially, CNN weights are not trained by gradient descent — instead, they are *generated* by a CPPN, a function that maps spatial coordinates to weight values. This produces structured, geometrically coherent weight patterns that are more amenable to evolutionary search.

## Evolutionary Training

A population of CPPNs is evolved using a genetic algorithm, where fitness is measured by sustained cell count over a simulation episode. Populations undergo selection, crossover, and mutation across generations, with multiprocessing used to evaluate candidates in parallel. Trained models are saved and can be loaded for continued training or interactive simulation.

## Environment

The simulation supports multiple environment types — static energy masks, sine wave patterns, and dynamic moving Perlin noise terrain — allowing us to test organism adaptability across varying and non-stationary resource distributions. Boundary conditions are circular (toroidal), eliminating edge artifacts.

## Implementation

The simulation is built in Python with PyTorch for GPU-accelerated tensor operations (CUDA/MPS) and OpenGL for real-time visualization. Key modules include the organism manager (cell topology and energy matrices), the CNN/CPPN controller, the evolution driver, and an interactive renderer with multiple display modes.

## Figures

**Figure 1 — Tiled colony phase** (ENERGY_DECAY=0.002, REPRODUCTION_THRESHOLD=0.2): A distinct evolved network produces spatially periodic clusters of ~30–50 cells, each exhibiting a center-dark / ring-bright energy pattern. 4,112 cells are active. Cell color encodes organism state: white = high energy, red = low sharing rate, green = hidden channel state (h0/h1). Blue/cyan pixels are terrain energy sources — part of the environment, not the organism.

**Figure 2 — Single-blob phase** (ENERGY_DECAY=0.005, REPRODUCTION_THRESHOLD=0.05): A separately evolved network under higher decay and lower reproduction threshold produces a single compact colony of 886 cells with a white high-energy core and red low-sharing periphery. Blue/cyan pixels again represent terrain energy sources. The two morphologies reflect different evolved strategies, not the same network under different parameters.

## Literature Review

This work sits at the intersection of three research threads. Neural cellular automata (NCA) — introduced by Mordvintsev et al. (2020) and extended in Niklasson et al. (2021) — establish the paradigm of a shared CNN as a per-cell update rule, with per-cell hidden state channels. Indirect genetic encoding via CPPNs originates with Stanley et al. (2009) (HyperNEAT); the closest prior combination of CPPNs with CA is CA-NEAT (Nichele et al., 2017), where a CPPN directly computes cell states — here, the CPPN instead generates CNN weight tensors, a distinct two-stage indirect encoding. The thermodynamic framing draws on Prigogine (1977): organisms are dissipative structures maintained by continuous energy throughput, with an explicit per-tick conservation identity. Flow-Lenia (Plantec et al., 2023) is the closest work on mass-conserving CA, but uses continuous physics-derived flow without terrain harvesting, neural update rules, or evolutionary search. The genetic algorithm approach to evolving CA rules follows Mitchell et al. (1993). Orientation equivariance under the C₈ rotation group is grounded in Weiler et al. (2018). No prior work combines CPPN-generated CNN weights, discrete thermodynamic bookkeeping, parent-child hidden-state inheritance, and GA-based fitness optimization in a single framework.

## Sources

- Mordvintsev et al. (2020). Growing Neural Cellular Automata. *Distill*. https://doi.org/10.23915/distill.00023
- Niklasson et al. (2021). Self-Organising Textures. *Distill*. https://doi.org/10.23915/distill.00027.003
- Stanley, D'Ambrosio & Gauci (2009). A Hypercube-Based Encoding for Evolving Large-Scale Neural Networks. *Artificial Life*, 15(2), 185–212.
- Nichele et al. (2017). CA-NEAT. *IEEE Trans. Cognitive and Developmental Systems*, 10(3), 687–700.
- Mitchell, Hraber & Crutchfield (1993). Revisiting the Edge of Chaos. *SFI Working Paper 93-03-014*.
- Prigogine, I. (1977). Time, Structure and Fluctuations. Nobel Lecture.
- Plantec et al. (2023). Flow-Lenia. *Artificial Life*, 31(2), 228–248. https://direct.mit.edu/artl/article/31/2/228/130572
- Weiler, Hamprecht & Storath (2018). Learning Steerable Filters for Rotation Equivariant CNNs. *CVPR*, 849–858.
- Daymude, Richa & Weber (2021). Bio-Inspired Energy Distribution for Programmable Matter. *ICDCN*. https://arxiv.org/abs/2007.04377
- Langton, C. G. (1986). Studying Artificial Life with Cellular Automata. *Physica D*, 22, 120–149.
- Barbieux (2024). Coralai. *ALife 2024*. https://arxiv.org/abs/2406.09654
- Najarro et al. (2022). HyperNCA. *arXiv:2204.11674*.

---

*For access to the codebase or to discuss collaboration opportunities, please reach out directly.*
