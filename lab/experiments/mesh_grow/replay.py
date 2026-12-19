"""How a checkpoint of this experiment plays: a closed triangle mesh growing from a prism into a cylinder.

The frame is the mesh drawn as a surface: its triangles lit, filled and drawn far to near, with their edges as faint
lines. Colour runs along the cylinder's axis (dark at one end, amber at the other). The target cylinder's surface
shows as pale dots, hidden where the mesh is in front. Drag the sim to turn the camera (double-click: back to the
starting view). Layouts: "fixed" is the first held-out start (seed 777, never seen in training), "random" a fresh
one; the "rough" case starts from a 3x noisier prism than training used."""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import torch

import render as paint
from sim_base import Case, Sim

from mesh_grow.model import Batch, cylinder_points, measure
from mesh_grow.train import make_nca, start

try:  # code frozen before scan targets has only the cylinder
    from mesh_grow.train import target_of
except ImportError:
    def target_of(cfg):
        return cylinder_points(int(cfg["target_points"]))

try:  # code frozen before surface scoring scores cells only
    from mesh_grow.train import measure_of
except ImportError:
    def measure_of(cfg, b, pts, volume=False):
        return measure(b, pts)

CASE_DEFS = [("grow", "grow the prism into the cylinder", 1.0), ("rough", "the same, from a 3x noisier prism", 3.0)]
SIZE = 512
FILL = 0.42
VIEW = (-70.0, 25.0)  # tilt, turn (degrees): the cylinder's axis runs up the frame
LIGHT = np.array([-0.4, 0.5, 0.77])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
DOTS = cylinder_points(700, seed=3).numpy()  # the target, drawn sparsely


def _camera(tilt=VIEW[0], turn=VIEW[1]):
    a, b = math.radians(tilt), math.radians(turn)
    rz = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    return rx @ rz


def _centre(x: np.ndarray, f: np.ndarray) -> np.ndarray:
    a, b, c = x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)[:, None]
    return ((a + b + c) / 3 * area).sum(0) / max(float(area.sum()), 1e-9)


def fit(x: np.ndarray, size: int = SIZE, dots: np.ndarray = DOTS) -> float:
    """Pixels per unit that fit the mesh and the target in the frame, whichever way the camera turns."""
    r = max(float(np.linalg.norm(x - x.mean(0), axis=1).max()), float(np.linalg.norm(dots, axis=1).max()))
    return FILL * size / max(r, 1.0)


def draw(x: np.ndarray, f: np.ndarray, size: int = SIZE, scale: float = None, cam: np.ndarray = None,
         dots: np.ndarray = DOTS, span: float = 15.0, centre: np.ndarray = None) -> np.ndarray:
    """(N, 3) vertices and (F, 3) triangles -> (size, size, 4) RGBA, the mesh centred like the fit is."""
    from PIL import Image, ImageDraw
    cam = _camera() if cam is None else cam
    ss = 2 if size > 256 else 3
    big = size * ss
    scale = (scale or fit(x, size)) * ss
    c0 = _centre(x, f) if centre is None else centre  # the view's centre (pinned by the sim)
    p = (x - c0) @ cam.T
    uv = np.stack([big / 2 + p[:, 0] * scale, big / 2 - p[:, 1] * scale], -1)
    tri = p[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    lit = 0.28 + 0.72 * np.abs(n @ LIGHT)
    zc = (x - c0)[f][:, :, 2].mean(1)  # along the cylinder's axis, for colour
    col = paint.heat(np.clip(0.5 + zc / span, 0.08, 0.95)) * lit[:, None]
    depth = tri[:, :, 2].mean(1)
    q = dots @ cam.T
    quv = np.stack([big / 2 + q[:, 0] * scale, big / 2 - q[:, 1] * scale], -1)
    order = np.argsort(np.concatenate([depth, q[:, 2]]), kind="stable")
    img = Image.new("RGB", (big, big), tuple(int(c * 255) for c in paint.BG))
    d = ImageDraw.Draw(img)
    line = max(1, round(ss * size / 512))
    dot = max(1.0, 0.9 * ss * size / 512)
    for k in order:
        if k >= len(f):
            u, v = quv[k - len(f)]
            d.ellipse([u - dot, v - dot, u + dot, v + dot], fill=(150, 156, 170))
            continue
        c = tuple(int(v * 255) for v in np.clip(col[k], 0, 1))
        corners = [tuple(uv[i]) for i in f[k]]
        d.polygon(corners, fill=c)
        d.line(corners + corners[:1], fill=tuple(int(v * 0.6) for v in c), width=line)
    img = img.resize((size, size), Image.LANCZOS)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = np.asarray(img)
    rgba[..., 3] = 255
    return rgba


class GrowSim(Sim):
    backend = "mesh_grow"

    def __init__(self, path, blob, family):
        super().__init__(path, blob, torch.device("cpu"))
        self.family = family
        self.cfg = blob["cfg"]
        self.ticks_n = int(self.cfg.get("eval_ticks", 56))
        self.model = make_nca(self.cfg)
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval()
        self.pts = target_of({"target_points": 2048, **self.cfg})
        if self.cfg.get("target", "cylinder") == "cylinder":
            self.dots, self.span = DOTS, 15.0
        else:  # a scan: some of its points, and colour over its height
            self.dots = self.pts.cover[:900].numpy()
            self.span = float(self.pts.cover[:, 2].max() - self.pts.cover[:, 2].min())
        self._cases = [Case(cid, label, {}, "") for cid, label, _ in CASE_DEFS]
        self.layout = "fixed"
        self.view = list(VIEW)
        self.reset()

    def control(self, cid, value=None) -> None:
        """view:turn {dx, dy} (screen pixels dragged) turns the camera; view:reset goes back to the start."""
        if cid == "view:turn":
            v = value or {}
            self.view[1] += 0.4 * float(v.get("dx", 0))
            self.view[0] = float(np.clip(self.view[0] + 0.4 * float(v.get("dy", 0)), -175, 5))
        elif cid == "view:reset":
            self.view = list(VIEW)

    def cases(self) -> List[Case]:
        return self._cases

    @property
    def info(self) -> Dict:
        grow = bool(int(self.cfg.get("grow", 1)))
        arch = (f"neural CA on a closed triangle mesh growing from a prism (edges over {self.cfg['split_len']} split), "
                f"up to {self.cfg['max_faces']} triangles" if grow else
                f"neural CA on a fixed closed mesh of {self.cfg['max_faces']} triangles")
        return {"backend": self.backend, "family": self.family, "arch": arch,
                "task": ("shape the closed mesh into the capped cylinder (its surface: pale dots)"
                         if self.cfg.get("target", "cylinder") == "cylinder" else
                         "shape the closed mesh to the scanned figure (its surface: pale dots)"), "grid": SIZE,
                "ticks": self.ticks_n, "warmup": 0, "cases": [c.__dict__ for c in self._cases],
                "layouts": ["fixed", "random"], "layers": ["points"], "drag": "turn",
                "layer_defs": [{"key": "points", "hotkey": "p", "label": "Points", "on": True, "title": "The target's points (pale dots)"}],
                "fidelity": "exact"}

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = self.case_by_id(case)
        if layout:
            self.layout = layout
        s = 777 if self.layout != "random" else (int(seed) if seed is not None else int(torch.randint(0, 2 ** 31, (1,))))
        noise = float(self.cfg["noise"]) * dict((c, k) for c, _, k in CASE_DEFS)[self.case.id]
        self.b = start(self.cfg, 1, noise, s)
        self.gen = torch.Generator().manual_seed(s + 1)
        self.tick = 0
        self.zoom = fit(self.dots, dots=self.dots)  # framed once, for the target: the camera never moves by itself

    @torch.no_grad()
    def step(self, k: int = 1) -> None:
        for _ in range(max(1, int(k))):
            if self.done() and not self.past_end:
                return
            self.model.tick(self.b, self.gen)
            self.tick += 1

    def _m(self):
        m = measure_of(self.cfg, self.b, self.pts)
        return float(m["rmsd"][0]), int(m["faces"][0]), bool(m["success"][0])

    def frame(self, layers=None):
        err, faces, ok = self._m()
        dots = self.dots if (layers or {}).get("points", True) else self.dots[:0]
        if self.tick == 0 or getattr(self, "_pin", None) is None:  # the camera never follows the mesh
            self._pin = _centre(self.b.xs[0].numpy(), self.b.fs[0])
        return draw(self.b.xs[0].numpy(), self.b.fs[0], scale=self.zoom, cam=_camera(*self.view), dots=dots,
                    span=self.span, centre=self._pin), {
            "tick": self.tick, "ticks": self.ticks_n, "case": self.case.id, "layout": self.layout, "markers": [],
            "readouts": {"shape error": {"now": err, "peak": err, "target": None},
                         "triangles": {"now": faces, "peak": faces, "target": None}}}

    def outcome(self):
        if not self.done():
            return None
        return {"correct": self._m()[2], "fired": ""}


def build(path, blob, family, run):
    return GrowSim(path, blob, family)
