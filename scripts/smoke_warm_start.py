#!/usr/bin/env python3
"""Warm-start from a saved genome, then run one NEAT generation (regression for species fitness None)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import main as M
from es_hyperneat import ESHyperNEATPopulation


def main():
    seed = os.path.join(ROOT, "data", "cnn_es_4862_gen22_11.890355.genome.pkl")
    pop = ESHyperNEATPopulation(M.device, pop_size=8, cargo_cnn_cls=M.CargoCNN)
    assert pop.load_genome_file(seed), "warm-start failed"
    fits = [0.1 * i for i in range(len(pop.subjects))]
    pop.tell_and_step(fits)
    print("WARM START OK; generation", pop.generation)


if __name__ == "__main__":
    main()
