"""How a checkpoint of this experiment plays: a flat sheet of cells folding itself in 3-D.

The frame is the sheet drawn as a surface: each square of four neighbouring cells is a lit, filled patch, drawn
far to near, with its edges as faint lattice lines. Colour runs across the sheet's width (teal at one long edge,
amber at the other), so the seam shows where the two edges meet. Drag the sim to turn the camera (double-click:
back to the starting view); the thumbnails use the starting view. Layouts: "fixed" is the first held-out start (seed 777, never seen in training),
"random" a fresh one; the "rough" case starts from a 3x noisier sheet than training used."""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import torch

import render as paint
from sim_base import Case, Sim

from sheet_fold.model import FoldNCA, flat_sheet, measure

CASE_DEFS = [("roll", "fold the flat sheet into a cylinder", 1.0), ("rough", "the same, from a 3x noisier sheet", 3.0)]
SIZE = 512  # frame pixels (the viewer's previews shrink it for thumbnails)
FILL = 0.42  # the sheet's farthest cell from its centre sits this fraction of the frame from the middle
VIEW = (-55.0, 25.0)  # starting camera: tilt, turn (degrees)
LIGHT = np.array([-0.4, 0.5, 0.77])  # in camera space: from upper left, toward the viewer
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def _camera(tilt=VIEW[0], turn=VIEW[1]):
    a, b = math.radians(tilt), math.radians(turn)
    rz = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    return rx @ rz


CAM = _camera()


def fit(x: np.ndarray, size: int = SIZE) -> float:
    """Pixels per unit that fit this sheet in the frame, whichever way the camera turns (by its farthest cell)."""
    r = float(np.linalg.norm(x.reshape(-1, 3) - x.reshape(-1, 3).mean(0), axis=-1).max())
    return FILL * size / max(r, 1.0)


def draw(x: np.ndarray, size: int = SIZE, scale: float = None, cam: np.ndarray = None,
         lattice: str = "square", pts: np.ndarray = None, centre: np.ndarray = None) -> np.ndarray:
    """(w, l, 3) cell positions -> (size, size, 4) RGBA: the lattice's faces (square: quads; triangular: its
    triangles), filled, lit and sorted by depth."""
    if lattice == "triangular":
        return _draw_tri(x, size, scale, cam, pts, centre)
    from PIL import Image, ImageDraw
    w, l, _ = x.shape
    ss = 2 if size > 256 else 3  # supersampling, for smooth edges
    big = size * ss
    scale = (scale or size / (max(w, l) + 6)) * ss
    c0 = x.reshape(-1, 3).mean(0) if centre is None else centre  # the view's centre (pinned by the sims)
    p = (x - c0) @ (CAM if cam is None else cam).T  # camera space: x right, y up, z to viewer
    uv = np.stack([big / 2 + p[..., 0] * scale, big / 2 - p[..., 1] * scale], -1)
    q = np.stack([p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]], 2)  # (w-1, l-1, 4, 3) corners
    n = np.cross(q[:, :, 2] - q[:, :, 0], q[:, :, 3] - q[:, :, 1])
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    lit = 0.28 + 0.72 * np.abs(n @ LIGHT)  # two-sided: the sheet has no inside or outside
    depth = q[..., 2].mean(-1)
    col = paint.heat(np.linspace(0.15, 0.95, w - 1))[:, None, :].repeat(l - 1, 1) * lit[..., None]
    img = Image.new("RGB", (big, big), tuple(int(c * 255) for c in paint.BG))
    d = ImageDraw.Draw(img)
    line = max(1, round(ss * size / 512))
    order = np.argsort(depth, axis=None)  # far first: nearer patches cover them
    if pts is not None:  # a scanned target's points, as pale dots, in depth order with the patches
        tq = pts @ (CAM if cam is None else cam).T
        quv = np.stack([big / 2 + tq[:, 0] * scale, big / 2 - tq[:, 1] * scale], -1)
        order = np.argsort(np.concatenate([depth.reshape(-1), tq[:, 2]]), kind="stable")
        dot = max(1.0, 0.9 * ss * size / 512)
    for k in order:
        if k >= depth.size:
            u, v = quv[k - depth.size]
            d.ellipse([u - dot, v - dot, u + dot, v + dot], fill=(196, 202, 214))
            continue
        i, j = divmod(int(k), l - 1)
        c = tuple(int(v * 255) for v in np.clip(col[i, j], 0, 1))
        edge = tuple(int(v * 0.6) for v in c)
        corners = [tuple(uv[i + di, j + dj]) for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1))]
        d.polygon(corners, fill=c)  # (a polygon outline wider than 1 px is PIL's slow path: lines are fast)
        d.line(corners + corners[:1], fill=edge, width=line)
    img = img.resize((size, size), Image.LANCZOS)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = np.asarray(img)
    rgba[..., 3] = 255
    return rgba


def _draw_tri(x, size, scale, cam, pts=None, centre=None):
    """The triangular lattice: each patch (i, j), (i+1, j), (i, j+1), (i+1, j+1) is its two triangles, whose
    edges are all neighbour links: (i, j)-(i+1, j)-(i, j+1) and (i+1, j)-(i+1, j+1)-(i, j+1). With `pts` (a
    scanned target, centred where the sheet is), its points are drawn as small pale dots, in depth order with the
    triangles, so the sheet hides the ones behind it."""
    from PIL import Image, ImageDraw
    w, l, _ = x.shape
    ss = 2 if size > 256 else 3
    big = size * ss
    scale = (scale or size / (max(w, l) + 6)) * ss
    p = (x - (x.reshape(-1, 3).mean(0) if centre is None else centre)) @ (CAM if cam is None else cam).T
    uv = np.stack([big / 2 + p[..., 0] * scale, big / 2 - p[..., 1] * scale], -1)
    shapes = (((0, 0), (1, 0), (0, 1)), ((1, 0), (1, 1), (0, 1)))
    tris = np.stack([np.stack([p[di:w - 1 + di, dj:l - 1 + dj] for di, dj in t], 2) for t in shapes], 2)  # (w-1, l-1, 2, 3, 3)
    n = np.cross(tris[..., 1, :] - tris[..., 0, :], tris[..., 2, :] - tris[..., 0, :])
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    lit = 0.28 + 0.72 * np.abs(n @ LIGHT)
    depth = tris[..., 2].mean(-1)
    col = paint.heat(np.linspace(0.15, 0.95, w - 1))[:, None, None, :] * lit[..., None]
    img = Image.new("RGB", (big, big), tuple(int(c * 255) for c in paint.BG))
    d = ImageDraw.Draw(img)
    line = max(1, round(ss * size / 512))
    order = list(np.argsort(depth, axis=None))
    if pts is not None:
        q = pts @ (CAM if cam is None else cam).T
        quv = np.stack([big / 2 + q[:, 0] * scale, big / 2 - q[:, 1] * scale], -1)
        flat = depth.reshape(-1)
        both = np.concatenate([flat, q[:, 2]])
        order = list(np.argsort(both, kind="stable"))
        dot = max(1.0, 0.9 * ss * size / 512)
    for k in order:
        if k >= depth.size:  # a target point
            u, v = quv[k - depth.size]
            d.ellipse([u - dot, v - dot, u + dot, v + dot], fill=(196, 202, 214))
            continue
        i, rest = divmod(int(k), (l - 1) * 2)
        j, t = divmod(rest, 2)
        c = tuple(int(v * 255) for v in np.clip(col[i, j, t], 0, 1))
        corners = [tuple(uv[i + di, j + dj]) for di, dj in shapes[t]]
        d.polygon(corners, fill=c)
        d.line(corners + corners[:1], fill=tuple(int(v * 0.6) for v in c), width=line)
    img = img.resize((size, size), Image.LANCZOS)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = np.asarray(img)
    rgba[..., 3] = 255
    return rgba


class FoldSim(Sim):
    backend = "sheet_fold"

    def __init__(self, path, blob, family):
        super().__init__(path, blob, torch.device("cpu"))
        self.family = family
        self.cfg = blob["cfg"]
        self.w, self.l = int(self.cfg["width"]), int(self.cfg["length"])
        self.ticks_n = int(self.cfg.get("eval_ticks", 56))
        self.lattice = self.cfg.get("lattice", "square")
        # Only a run on another lattice passes it: older runs replay with frozen code that has no such argument.
        self._lat = {} if self.lattice == "square" else {"lattice": self.lattice}
        self.hold = self.cfg.get("hold", "none")
        self.target = self.cfg.get("target", "cylinder")
        self.pts = None
        if self.target != "cylinder":  # a scanned shape (only runs made with the scan code have one)
            from sheet_fold.model import scan_target
            self.pts = scan_target(self.target, self.w, self.l, self.lattice)
        self._hold = {} if self.hold == "none" else {"hold": self.hold}
        self.model = FoldNCA(int(self.cfg["hidden"]), int(self.cfg["mlp"]), self.cfg["sense"],
                             float(self.cfg["fire"]), float(self.cfg["max_move"]), **self._lat, **self._hold)
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval()
        self._cases = [Case(cid, label, {}, "") for cid, label, _ in CASE_DEFS]
        self.layout = "fixed"
        self.view = list(VIEW)  # the camera, turned by dragging the sim (control "view:turn")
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
        task = ("fold the flat sheet into a cylinder, its two long edges meeting" if self.pts is None
                else "shape the flat sheet to the scanned figure (its points: pale dots)")
        return {"backend": self.backend, "family": self.family, "arch": f"neural CA on a {self.w}x{self.l} {self.lattice} sheet in 3-D" + (", edges held at length" if self.hold != "none" else ""),
                "task": task, "grid": SIZE,
                "ticks": self.ticks_n, "warmup": 0, "cases": [c.__dict__ for c in self._cases],
                "layouts": ["fixed", "random"], "drag": "turn",
                # a scanned target's points can be hidden; a cylinder run has one picture
                "layers": ["points"] if self.pts is not None else [],
                "layer_defs": [{"key": "points", "hotkey": "p", "label": "Points", "on": True, "title": "The target's points (pale dots)"}] if self.pts is not None else [],
                "fidelity": "exact"}

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = self.case_by_id(case)
        if layout:
            self.layout = layout
        s = 777 if self.layout != "random" else (int(seed) if seed is not None else int(torch.randint(0, 2 ** 31, (1,))))
        noise = float(self.cfg["noise"]) * dict((c, k) for c, _, k in CASE_DEFS)[self.case.id]
        self.x = flat_sheet(1, self.w, self.l, noise, torch.Generator().manual_seed(s), **self._lat)
        self.h = torch.zeros(1, self.w, self.l, self.model.hidden)
        self.gen = torch.Generator().manual_seed(s + 1)
        self.tick = 0
        self.zoom = fit(self.x[0].numpy())  # framed once, for the flat sheet: the camera never moves by itself

    @torch.no_grad()
    def step(self, k: int = 1) -> None:
        for _ in range(max(1, int(k))):
            if self.done() and not self.past_end:
                return
            self.x, self.h = self.model(self.x, self.h, self.gen)
            self.tick += 1

    def _m(self):
        if self.pts is not None:
            from sheet_fold.model import measure_scan
            m = measure_scan(self.x, self.pts)
            return float(m["rmsd"][0]), float(m["coverage"][0]), bool(m["success"][0])
        m = measure(self.x, self.w, self.l, **self._lat)
        return float(m["rmsd"][0]), float(m["seam"][0]), bool(m["success"][0])

    def frame(self, layers=None):
        rmsd, seam, ok = self._m()
        show = (layers or {}).get("points", True)
        extra = {"pts": self.pts.numpy()} if self.pts is not None and show else {}
        second = "seam gap" if self.pts is None else "coverage"
        if self.tick == 0 or getattr(self, "_pin", None) is None:  # the camera never follows the sheet
            self._pin = self.x[0].numpy().reshape(-1, 3).mean(0)
        return draw(self.x[0].numpy(), scale=self.zoom, cam=_camera(*self.view), lattice=self.lattice,
                    centre=self._pin, **extra), {
            "tick": self.tick, "ticks": self.ticks_n, "case": self.case.id, "layout": self.layout, "markers": [],
            "readouts": {"shape error": {"now": rmsd, "peak": rmsd, "target": None},
                         second: {"now": seam, "peak": seam, "target": None}}}

    def outcome(self):
        if not self.done():
            return None
        return {"correct": self._m()[2], "fired": ""}





# ---- the growing sheet (grow=1, sheet_fold.grow) --------------------------------------------------------------
GROW_CASES = [("grow", "grow the patch and roll it into the tube", 1.0), ("rough", "the same, from a 3x noisier patch", 3.0)]
GROW_VIEW = (-62.0, 20.0)  # the finished tube's axis up the frame, tipped toward the viewer: its side and its open end


def _axis_frame(x: np.ndarray, f: np.ndarray) -> np.ndarray:
    """A rotation taking a rolled sheet's tube axis to +z: the direction its faces' normals avoid (the smallest
    eigenvector of their area-weighted scatter), whichever way the sheet chose to roll."""
    a, b, c = x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]
    n = np.cross(b - a, c - a)  # length = twice the area: area-weighted
    w, v = np.linalg.eigh(n.T @ n)
    ax = v[:, 0]
    e1 = np.cross(ax, [1.0, 0.0, 0.0] if abs(ax[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    return np.stack([e1, np.cross(ax, e1), ax])  # rows: world x, y, z in the sheet's own frame


def _centre(x: np.ndarray, f: np.ndarray) -> np.ndarray:
    a, b, c = x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)[:, None]
    return ((a + b + c) / 3 * area).sum(0) / max(float(area.sum()), 1e-9)


def draw_mesh(x: np.ndarray, f: np.ndarray, dots: np.ndarray, scale: float, cam: np.ndarray,
              size: int = SIZE, centre: np.ndarray = None) -> np.ndarray:
    """(N, 3) cells and (F, 3) triangles -> (size, size, 4) RGBA: triangles lit and drawn far to near, the target
    tube's points as pale dots. Colour runs along the tube's axis."""
    from PIL import Image, ImageDraw
    ss = 2 if size > 256 else 3
    big = size * ss
    scale = scale * ss
    c0 = _centre(x, f) if centre is None else centre  # the view's centre (pinned by the sim)
    p = (x - c0) @ cam.T
    uv = np.stack([big / 2 + p[:, 0] * scale, big / 2 - p[:, 1] * scale], -1)
    tri = p[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    lit = 0.28 + 0.72 * np.abs(n @ LIGHT)
    zc = (x - c0)[f][:, :, 2].mean(1)
    col = paint.heat(np.clip(0.5 + zc / 15.0, 0.08, 0.95)) * lit[:, None]
    q = dots @ cam.T
    quv = np.stack([big / 2 + q[:, 0] * scale, big / 2 - q[:, 1] * scale], -1)
    order = np.argsort(np.concatenate([tri[:, :, 2].mean(1), q[:, 2]]), kind="stable")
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


class GrowSheetSim(Sim):
    backend = "sheet_fold"

    def __init__(self, path, blob, family):
        from sheet_fold import grow, meshsheet
        super().__init__(path, blob, torch.device("cpu"))
        self.g3 = int(blob["cfg"].get("grow", 0)) == 3
        self.g = meshsheet if self.g3 else grow
        self.family = family
        self.cfg = blob["cfg"]
        self.ticks_n = int(self.cfg.get("eval_ticks", 56))
        self.model = self.g.make_nca(self.cfg)
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval()
        self.pts = grow.tube_points(int(self.cfg.get("tube_points", 2048)))
        full = (meshsheet.full_target(int(self.cfg["width"]), int(self.cfg["length"])).numpy() if self.g3
                else grow.tube_points(700, seed=3).numpy())
        r = float(np.linalg.norm(full, axis=1).max())  # framed for the finished tube
        self.zoom = FILL * SIZE / r
        self.plane = self.g3 and self.cfg.get("score", "pair") in ("plane", "surface")
        self.case_list = GROW_CASES + ([("tear", "grow, tear a corner off halfway, and heal", 1.0)] if self.plane else [])
        self._cases = [Case(cid, label, {}, "") for cid, label, _ in self.case_list]
        self.layout = "fixed"
        self.view = list(GROW_VIEW)
        self.reset()

    def control(self, cid, value=None) -> None:
        if cid == "view:turn":
            v = value or {}
            self.view[1] += 0.4 * float(v.get("dx", 0))
            self.view[0] = float(np.clip(self.view[0] + 0.4 * float(v.get("dy", 0)), -175, 5))
        elif cid == "view:reset":
            self.view = list(GROW_VIEW)

    def cases(self) -> List[Case]:
        return self._cases

    @property
    def info(self) -> Dict:
        return {"backend": self.backend, "family": self.family,
                "arch": f"neural CA on a growing triangle sheet (edges over {self.cfg['split_len']} split), up to "
                        f"{self.cfg['max_faces']} triangles",
                "task": ("grow the small patch and roll it into the cylinder" if self.g3
                         else "grow the small patch and roll it into the open tube"), "grid": SIZE,
                "ticks": self.ticks_n, "warmup": 0, "cases": [c.__dict__ for c in self._cases],
                "layouts": ["fixed", "random"], "layers": [], "drag": "turn", "layer_defs": [],
                "fidelity": "exact"}

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = self.case_by_id(case)
        if layout:
            self.layout = layout
        s = 777 if self.layout != "random" else (int(seed) if seed is not None else int(torch.randint(0, 2 ** 31, (1,))))
        noise = float(self.cfg["noise"]) * dict((c, k) for c, _, k in self.case_list)[self.case.id]
        self._begin(noise, s)
        # The camera is set once per episode from where the sheet ends up: play it to the end unseen, take the
        # finished tube's axis and centre, then start again from the same seed (the rollout is deterministic).
        for _ in range(self.ticks_n):
            self._tick()
        x, f = self.s.xs[0].numpy(), self.s.fs[0]
        self._rot, self._pin = _axis_frame(x, f), _centre(x, f)
        self._begin(noise, s)

    def _begin(self, noise, s) -> None:
        self.tear_gen = torch.Generator().manual_seed(s + 2)
        self.s = self.g.start(self.cfg, 1, noise, s)
        self.gen = torch.Generator().manual_seed(s + 1)
        self.tick = 0

    def _tick(self) -> None:
        self.model.tick(self.s, self.gen)
        self.tick += 1
        if self.case.id == "tear" and self.tick == self.ticks_n // 2:
            self.g.tear(self.s, 0, self.tear_gen, int(self.cfg["tear_min"]), int(self.cfg["tear_max"]))

    @torch.no_grad()
    def step(self, k: int = 1) -> None:
        for _ in range(max(1, int(k))):
            if self.done() and not self.past_end:
                return
            self._tick()

    def _m(self):
        m = self.g.measure(self.s, self.pts)
        return float(m["rmsd"][0]), float(m["coverage"][0]), int(m["faces"][0]), bool(m["success"][0])

    def frame(self, layers=None):
        err, cov, faces, ok = self._m()
        x = (self.s.xs[0].numpy() - self._pin) @ self._rot.T  # the finished tube's frame: its axis along z
        return draw_mesh(x, self.s.fs[0], np.zeros((0, 3)), self.zoom, _camera(*self.view), centre=np.zeros(3)), {
            "tick": self.tick, "ticks": self.ticks_n, "case": self.case.id, "layout": self.layout, "markers": [],
            "readouts": {"shape error": {"now": err, "peak": err, "target": None},
                         ("seam gap" if self.g3 and not self.plane else "covered"): {"now": cov, "peak": cov, "target": None},
                         "triangles": {"now": faces, "peak": faces, "target": None}}}

    def outcome(self):
        if not self.done():
            return None
        return {"correct": self._m()[3], "fired": ""}


class GrowingFoldSim(FoldSim):
    """grow=2: FoldSim on a sheet that starts as 3 x 3 cells and grows to the full sheet (sheet_fold.growsheet)."""

    def __init__(self, path, blob, family):
        from sheet_fold import growsheet
        self.gs = growsheet
        super().__init__(path, blob, family)
        self.zoom = fit(self.full)

    @property
    def info(self) -> Dict:
        d = dict(super().info)
        d["arch"] = (f"neural CA on a {self.lattice} sheet growing from 3x3 to {self.w}x{self.l} (rows and columns "
                     f"inserted where links pass {self.cfg['split_len']})")
        d["task"] = "grow the 3x3 sheet to full size and fold it into a cylinder, its two long edges meeting"
        return d

    @torch.no_grad()
    def reset(self, case=None, layout=None, seed=None) -> None:
        self.case = self.case_by_id(case)
        if layout:
            self.layout = layout
        s = 777 if self.layout != "random" else (int(seed) if seed is not None else int(torch.randint(0, 2 ** 31, (1,))))
        noise = float(self.cfg["noise"]) * dict((c, k) for c, _, k in CASE_DEFS)[self.case.id]
        self.sheet = self.gs.start(self.cfg, 1, noise, s)[0]
        self.gen = torch.Generator().manual_seed(s + 1)
        self.tick = 0
        self.full = flat_sheet(1, self.w, self.l, 0.0, torch.Generator().manual_seed(0), **self._lat)[0].numpy()
        self.zoom = fit(self.full)  # framed for the full-size sheet, so the growth shows

    @torch.no_grad()
    def step(self, k: int = 1) -> None:
        for _ in range(max(1, int(k))):
            if self.done() and not self.past_end:
                return
            self.gs.tick(self.model, self.sheet, float(self.cfg["split_len"]), self.gen)
            self.tick += 1

    def _m(self):
        m = self.gs.measure(self.cfg, [self.sheet])
        return float(m["rmsd"][0]), float(m["seam"][0]), bool(m["success"][0])

    def frame(self, layers=None):
        rmsd, seam, ok = self._m()
        n = len(self.sheet.u) * len(self.sheet.v)
        if self.tick == 0 or getattr(self, "_pin", None) is None:  # the camera never follows the sheet
            self._pin = self.sheet.x[0].numpy().reshape(-1, 3).mean(0)
        return draw(self.sheet.x[0].numpy(), scale=self.zoom, cam=_camera(*self.view), lattice=self.lattice,
                    centre=self._pin), {
            "tick": self.tick, "ticks": self.ticks_n, "case": self.case.id, "layout": self.layout, "markers": [],
            "readouts": {"shape error": {"now": rmsd, "peak": rmsd, "target": None},
                         "seam gap": {"now": seam, "peak": seam, "target": None},
                         "cells": {"now": n, "peak": n, "target": None}}}


def build(path, blob, family, run):
    if int(blob["cfg"].get("grow", 0)) == 2:
        return GrowingFoldSim(path, blob, family)
    if int(blob["cfg"].get("grow", 0)):
        return GrowSheetSim(path, blob, family)
    return FoldSim(path, blob, family)
