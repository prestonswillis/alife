"""Excitable packet multiplexer (e65e91f): a 3x3 potential CA computes a field phi from the port masks;
packets from anode A slide down -grad(phi) on a gated FitzHugh-Nagumo medium. The select signal at B
sends them to cathode C1 (S >= 0) or C2 (S < 0)."""
from __future__ import annotations

from typing import Dict, List

import torch

import render as paint
from sim_base import snapshot
from sim_base import Case, Marker, Sim

DRIVE = 0.4  # a and |s| for the viewer's cases (training sampled 0.15-0.6)


class MuxSim(Sim):
    backend = "mux"

    def __init__(self, path, blob, device, family):
        super().__init__(path, blob, device)
        self.family = family
        self.mx = snapshot("mux", "excitable_mux")
        self.ex = snapshot("mux", "excitable")
        self.device = torch.device("cpu")  # the original code assumes CPU tensors (24x24 grid: cheap)
        self.model = self.mx.model_from_blob(blob).eval()
        self.lay = self.model.layout
        self.grid = int(self.lay["size"])
        self._cases = [
            Case("on+", "A on, select + → C1", {"A": DRIVE, "S": DRIVE}, "C1", {"C1": 1.0, "C2": 0.0}),
            Case("on−", "A on, select − → C2", {"A": DRIVE, "S": -DRIVE}, "C2", {"C1": 0.0, "C2": 1.0}),
            Case("off", "A off → both quiet", {"A": -DRIVE, "S": DRIVE}, "", {"C1": 0.0, "C2": 0.0}),
        ]
        self.reset("on+")

    def cases(self) -> List[Case]:
        return self._cases

    @property
    def info(self) -> Dict:
        return {"backend": self.backend, "family": self.family, "arch": "potential CA + gated FHN medium",
                "task": "packet multiplexer", "grid": self.grid, "ticks": int(self.model.horizon), "warmup": 0,
                "threshold": 0.0, "cases": [c.__dict__ for c in self._cases], "layouts": ["fixed"],
                "layers": ["waves", "port_glow", "conducts"]}

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = self.case_by_id(case if case is not None else (self.case.id if self.case else None))
        dev = self.model.source_mask.device
        a = torch.tensor([self.case.inputs["A"]], device=dev)
        s = torch.tensor([self.case.inputs["S"]], device=dev)
        self.a, self.s = a, s
        H = self.grid
        self.phi = self.model.compute_phi(s)
        u0, v0 = self.ex.rest_field(H, device=dev)
        self.u, self.v = u0[None].clone(), v0[None].clone()
        self.u_rest = float(u0[0, 0])
        gy, gx = self.ex.grad_phi(self.phi)
        gmag = torch.sqrt(gx * gx + gy * gy + 1e-8)
        gate = torch.sigmoid((gmag - self.model.gate_thresh) / self.model.gate_temp)
        amp = torch.clamp(a, min=0.0) * self.model.input_gain
        self.stim = amp.view(1, 1, 1) * self.model.source_mask.unsqueeze(0) * gate
        self.traces = {"C1": [], "C2": []}
        self.tick = 0

    @torch.no_grad()
    def step(self, n: int = 1) -> None:
        m = self.model
        for _ in range(max(1, int(n))):
            if self.done() and not getattr(self, "past_end", False):
                return
            self.u, self.v = self.ex.step_guided(self.u, self.v, self.phi, self.stim, alpha=m.alpha,
                                                 gate_thresh=m.gate_thresh, gate_temp=m.gate_temp)
            for k in ("C1", "C2"):
                y, x = self.lay[k.lower()]
                self.traces[k].append(float(self.u[0, y, x]))
            self.tick += 1

    def _level(self, raw: float) -> float:  # 0 at rest, ~1 at a packet's peak
        return max(0.0, (raw - self.u_rest) / self.ex.DISPLAY_U_SCALE)

    def frame(self, layers=None):
        layers = layers or {"waves": True, "port_glow": True}
        u = self.u[0].float().cpu().numpy()
        lvl = (u - self.u_rest) / self.ex.DISPLAY_U_SCALE
        under = paint.normalize(self.phi[0].float().cpu().numpy()) if layers.get("conducts") else None
        rgba = paint.compose(a=lvl if layers.get("waves", True) else None, underlay=under, shape=u.shape)
        fired = {k: (max(v) > 0.0 if v else False) for k, v in self.traces.items()}
        markers = [Marker("A", self.lay["source"], "input", self.case.inputs["A"] > 0.05),
                   Marker("B", self.lay["select"], "input", True, "#b4bcc6"),
                   Marker("C1", self.lay["c1"], "output", fired["C1"], "#fb7185"),
                   Marker("C2", self.lay["c2"], "output", fired["C2"], "#c084fc")]
        readouts = {k: {"now": self._level(v[-1]) if v else 0.0, "peak": self._level(max(v)) if v else 0.0,
                        "target": self.case.targets[k]} for k, v in self.traces.items()}
        err = max(abs(float(fired[k]) - t) for k, t in self.case.targets.items())
        return rgba, {"tick": self.tick, "ticks": int(self.model.horizon), "case": self.case.id, "layout": "fixed",
                      "markers": [m.to_json() for m in markers], "threshold": 0.0, "err": err,
                      "readouts": readouts, "inputs": {"A": float(lvl.max()), "B": 0.0}}

    @torch.no_grad()
    def outcome(self):
        """The rule each checkpoint was scored by. Later runs (spec records gate_thresh): a wanted cathode fires in
        both halves of the run and an unwanted one never fires. The first runs (3cb2, 378d; 12-tick horizon,
        before gate_thresh was recorded) were scored on any firing at all."""
        c1, c2, _, _ = self.model(self.a, self.s)
        T = c1.shape[1]
        mid = T // 2
        sustained_rule = "gate_thresh" in (self.blob.get("spec") or {})
        ok = True
        fired = {}
        for k, tr in (("C1", c1[0]), ("C2", c2[0])):
            anyf = bool(tr.max() > 0)
            fired[k] = anyf
            if self.case.targets[k] > 0.5:
                ok &= (bool(tr[:mid].max() > 0) and bool(tr[mid:].max() > 0)) if sustained_rule else anyf
            else:
                ok &= not anyf
        return {"fired": fired, "correct": ok}


def make(path, blob, dev, family):
    return MuxSim(path, blob, dev, family)
