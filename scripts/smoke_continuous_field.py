#!/usr/bin/env python3
"""One-generation smoke test for the continuous-field classic HyperNEAT path.

Run as a file (not stdin) so multiprocessing spawn can import the module.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import main as M
from es_hyperneat import ESHyperNEATPopulation


def main():
    pop = ESHyperNEATPopulation(M.device, pop_size=2, cargo_cnn_cls=M.CargoCNN)
    ev = M.CNNEvaluator(world_size=12, max_time=10, device=M.device)
    fits = ev.evaluate_population(pop.subjects, 2)
    print("fitnesses:", fits)
    pop.tell_and_step(fits)
    path = pop.save_best(1, max(fits), directory=os.path.join(ROOT, "data"))
    print("saved", path)
    print("SMOKE OK")


if __name__ == "__main__":
    main()
