"""The two quantum side projects of June 2026, replayed with their own frozen code.

quantum (da6f0a2): two bosonic modes A and B, each with an evolved Hamiltonian, coupled by a fixed beam
splitter. Fitness rewards a bipartite entanglement S near ½ ln n during and at the end of a 1,000-step
rollout. The frame is the joint photon-number distribution |ψ(n_A, n_B)|² (rows n_A, columns n_B).

quantum-2 (bb12f06): a Pauli-string Hamiltonian on 4 qubits (A = first two, B = last two), B pumped and
A damped (Lindblad). Fitness wants energy to flow into B (p_B) while S(A:B) stays in a band. The frame is
the population of each joint basis state (rows A's state, columns B's state)."""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import torch

import render as paint
from sim_base import Case, Sim


class QuantumModesSim(Sim):
    backend = "quantum"

    def __init__(self, path, blob, device, family):
        super().__init__(path, blob, device)
        from quantum import config as C, device as D, physics as P
        self.C, self.P = C, P
        self.dev, self.dt = D.get_device(), D.get_dtype()
        self.family = family
        self.n = int(blob["n"])
        self.steps = int(blob["steps_per_eval"])
        self.g, self.tau = float(blob["g"]), float(blob["dt"])
        self.A = blob["best_M_A"].to(self.dev, self.dt)
        self.B = blob["best_M_B"].to(self.dev, self.dt)
        self._cases = [Case("vacuum", "both modes start empty", {}, "")]
        self.reset()

    def cases(self) -> List[Case]:
        return self._cases

    @property
    def info(self) -> Dict:
        return {"backend": self.backend, "family": self.family, "arch": "evolved Hamiltonians on two modes",
                "task": "hold entanglement at ½ ln n", "grid": self.n, "ticks": self.steps, "warmup": 0,
                "threshold": None, "cases": [c.__dict__ for c in self._cases], "layouts": ["fixed"],
                "layers": ["waves"], "fidelity": "exact"}

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = self._cases[0]
        self.psi = self.P.initial_product_state(self.n, self.dt, self.dev, self.C.INITIAL_STATE)
        self.tick, self.score_sum = 0, 0.0
        self.S = float(self.P.reduced_entropy_from_psi(self.psi, self.n))

    @torch.no_grad()
    def step(self, k: int = 1) -> None:
        for _ in range(max(1, int(k))):
            if self.done() and not getattr(self, "past_end", False):
                return
            s, self.psi = self.P.evolution_step(self.A, self.B, self.psi, self.n, self.g, self.tau, self.dev)
            self.score_sum += s
            self.tick += 1
        self.S = float(self.P.reduced_entropy_from_psi(self.psi, self.n))

    def frame(self, layers=None):
        p = (self.psi.abs() ** 2).reshape(self.n, self.n).float().cpu().numpy()
        img = paint.compose(underlay=np.sqrt(paint.normalize(p, 0.0, max(1e-9, float(p.max())))),
                            underlay_strength=1.0, shape=p.shape)
        target = 0.5 * math.log(self.n)
        return img, {"tick": self.tick, "ticks": self.steps, "case": "vacuum", "layout": "fixed", "markers": [],
                     "threshold": None, "err": abs(self.S - target) / target,
                     "readouts": {"S": {"now": self.S, "peak": self.S, "target": target}}, "inputs": {}}

    def outcome(self):
        if not self.done():
            return None
        S = torch.tensor(self.S)
        fit = float(self.P.parabolic_entropy(S, self.n)) + self.score_sum / self.steps
        return {"correct": None, "entanglement": self.S, "fitness": fit}


class QuantumFlowSim(Sim):
    backend = "quantum2"

    def __init__(self, path, blob, device, family):
        super().__init__(path, blob, device)
        import config as C, dynamics as D, hamiltonian as H
        self.C, self.D = C, D
        self.family = family
        self.nq = int(blob["n_qubits"])
        self.genome = H.pad_genome([(float(c), s) for c, s in blob["genome"]], self.nq)
        self.steps = int(C.ROLLOUT_STEPS)
        self._cases = [Case(k, f"starts in the {k} state", {}, "") for k in C.TRAIN_INITIALS]
        self.reset()

    def cases(self) -> List[Case]:
        return self._cases

    @property
    def info(self) -> Dict:
        return {"backend": self.backend, "family": self.family, "arch": "evolved Pauli-string Hamiltonian",
                "task": "energy flow with regulated entanglement", "grid": 2 ** (self.nq // 2),
                "ticks": self.steps, "warmup": 0, "threshold": None, "cases": [c.__dict__ for c in self._cases],
                "layouts": ["fixed"], "layers": ["waves"], "fidelity": "exact"}

    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = self.case_by_id(case)
        C = self.C
        self.roll = self.D.run_rollout(self.genome, self.nq, C.DT, self.steps, self.case.id, C.DISORDER_SEED,
                                       drive_amp=C.DRIVE_AMP, drive_omega=C.DRIVE_OMEGA,
                                       dissipation_gamma=C.DISSIPATION_GAMMA)
        self.tick = 0

    def step(self, k: int = 1) -> None:
        self.tick = min(self.steps, self.tick + max(1, int(k)))

    def frame(self, layers=None):
        i = min(self.tick, len(self.roll["grids"]) - 1)
        grid = np.asarray(self.roll["grids"][i], dtype=np.float32)
        S = float(self.roll["entropies"][i])
        m = self.D.transfer_metrics_from_grid(grid, self.C.TRANSFER_LAMBDA)
        img = paint.compose(underlay=np.sqrt(np.clip(grid, 0, 1)), underlay_strength=1.0, shape=grid.shape)
        return img, {"tick": self.tick, "ticks": self.steps, "case": self.case.id, "layout": "fixed", "markers": [],
                     "threshold": None, "err": 0.0,
                     "readouts": {"S": {"now": S, "peak": S, "target": self.C.S_TARGET},
                                  "B excited": {"now": m["p_b_exc"], "peak": m["p_b_exc"], "target": None}},
                     "inputs": {}}

    def outcome(self):
        if not self.done():
            return None
        S = float(self.roll["entropies"][-1])
        return {"correct": self.C.S_LOW <= S <= self.C.S_HIGH, "entanglement": S}


def make_modes(path, blob, dev, family):
    return QuantumModesSim(path, blob, dev, family)


def make_flow(path, blob, dev, family):
    return QuantumFlowSim(path, blob, dev, family)
