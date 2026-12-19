"""A growing sheet (grow=1): an open triangle mesh that starts as a small flat patch and splits its stretched edges,
as the 3-D growing mesh does, rolling itself into a tube.

The start is a 3 x 3 patch of the triangular lattice (9 cells, 8 triangles, spacing 1) standing in the x-z plane.
Every vertex is a cell with a 3-D position and a hidden state, and runs the same small network every tick. A cell
senses its own hidden state and, over the cells it shares an edge with: the mean of their offsets from it and of
their hidden states, how many there are, whether it is on the sheet's open border, and the sheet's normal at it.

Growth is not learned directly: after the cells move, every edge longer than `split_len` is split at its midpoint
(an inner edge's two triangles become four; a border edge's one becomes two), until the sheet has `max_faces`
triangles. The new cell starts at the midpoint with the mean of the two ends' hidden states.

The target: the 24 x 16 sheet's cylinder, open at both ends: radius 24 / 2 pi along z, length 15. The loss is each
cell's squared distance to the tube plus each tube point's squared distance to its nearest cell (so the whole tube,
and so a closed seam, is needed), with the sheet centred.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

RADIUS, LENGTH = 24 / (2 * math.pi), 15.0
FIT_OK = 0.1  # "rolled": fit error under 0.1 radii, and COVER_OK of the tube within 1 spacing of a cell
COVER_OK = 0.95


def patch(n: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """An n x n patch of the triangular lattice in the x-z plane, centred: n^2 vertices, 2 (n-1)^2 triangles."""
    v, idx = [], {}
    for j in range(n):
        for i in range(n):
            idx[i, j] = len(v)
            v.append([i + j / 2, 0.0, j * math.sqrt(3) / 2])
    f = []
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i, j + 1], idx[i + 1, j + 1]
            f += [[a, b, c], [b, d, c]]
    v = np.array(v, dtype=np.float32)
    return v - v.mean(0), np.array(f, dtype=np.int64)


def edges_of(f: np.ndarray) -> np.ndarray:
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return np.unique(np.sort(e, 1), axis=0)


def border_cells(f: np.ndarray, n: int) -> np.ndarray:
    """(n,) 1 for a cell on an edge that only one triangle has (the sheet's open border)."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    u, c = np.unique(e, axis=0, return_counts=True)
    out = np.zeros(n, np.float32)
    out[u[c == 1].ravel()] = 1
    return out


def is_sheet(f: np.ndarray) -> bool:
    """A consistently oriented surface with a border: every edge in one or two triangles, a shared edge once each
    way round."""
    he = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).tolist()
    fwd = {tuple(x) for x in he}
    return len(fwd) == len(he)


def split_long(x: torch.Tensor, h: torch.Tensor, f: np.ndarray, split_len: float, max_faces: int):
    """Split edges longer than split_len, longest first, at most one per triangle this tick, until max_faces. A
    border edge has one triangle, which becomes two. The new cells are appended (midpoint, mean hidden state)."""
    if len(f) + 2 > max_faces:
        return x, h, f
    xd = x.detach().cpu().numpy()
    he = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    nf = len(f)
    owner = np.tile(np.arange(nf), 3)
    length = np.linalg.norm(xd[he[:, 0]] - xd[he[:, 1]], axis=1)
    twin = {(a, b): i for i, (a, b) in enumerate(he.tolist())}
    # each undirected edge once: an inner edge by its a < b half, a border edge by its only half
    keep = np.array([a < b or (b, a) not in twin for a, b in he.tolist()])
    cand = np.where((length > split_len) & keep)[0]
    if len(cand) == 0:
        return x, h, f
    used = np.zeros(nf, bool)
    faces = f.tolist()
    pairs = []
    for i in cand[np.argsort(-length[cand])]:
        a, b = he[i]
        j = twin.get((b, a))
        fs = [owner[i]] + ([owner[j]] if j is not None else [])
        if any(used[k] for k in fs):
            continue
        if len(faces) + len(fs) > max_faces:
            break
        for k in fs:
            used[k] = True
        m = x.shape[0] + len(pairs)
        pairs.append((a, b))
        for fk in fs:
            tri = faces[fk]
            r = [v for v in tri if v != a and v != b][0]
            k = tri.index(a)
            if tri[(k + 1) % 3] == b:  # winding a -> b -> r
                faces[fk] = [a, m, r]
                faces.append([m, b, r])
            else:  # winding b -> a -> r
                faces[fk] = [m, a, r]
                faces.append([b, m, r])
    if not pairs:
        return x, h, f
    pa = torch.tensor([p for p, _ in pairs])
    pb = torch.tensor([q for _, q in pairs])
    return (torch.cat([x, (x[pa] + x[pb]) / 2]), torch.cat([h, (h[pa] + h[pb]) / 2]),
            np.array(faces, dtype=np.int64))


class Sheets:
    """n growing sheets (each its own cells and triangles), stacked into one graph for the network."""

    def __init__(self, xs: List[torch.Tensor], hs: List[torch.Tensor], fs: List[np.ndarray]):
        self.xs, self.hs, self.fs = xs, hs, fs

    @staticmethod
    def start(n: int, noise: float, gen: torch.Generator, hidden: int) -> "Sheets":
        v, f = patch()
        v = torch.from_numpy(v)
        return Sheets([v + noise * torch.randn(v.shape, generator=gen) for _ in range(n)],
                      [torch.zeros(len(v), hidden) for _ in range(n)], [f.copy() for _ in range(n)])

    def graph(self):
        offs = np.cumsum([0] + [len(x) for x in self.xs])
        e = np.concatenate([edges_of(f) + o for f, o in zip(self.fs, offs)])
        e = np.concatenate([e, e[:, ::-1]])
        f = np.concatenate([f + o for f, o in zip(self.fs, offs)])
        border = np.concatenate([border_cells(f_, len(x)) for f_, x in zip(self.fs, self.xs)])
        return (torch.cat(self.xs), torch.cat(self.hs), torch.from_numpy(e.copy()), torch.from_numpy(f),
                torch.from_numpy(border)[:, None], offs)


def vertex_normals(x: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    n = torch.linalg.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
    out = torch.zeros_like(x)
    for k in range(3):
        out = out.index_add(0, f[:, k], n)
    return out / out.norm(dim=1, keepdim=True).clamp_min(1e-6)


class GrowSheetNCA(nn.Module):
    def __init__(self, hidden: int = 16, mlp: int = 128, fire: float = 0.5, max_move: float = 0.6,
                 h_clip: float = 3.0, split_len: float = 2.0, max_faces: int = 512):
        super().__init__()
        self.hidden, self.fire, self.max_move, self.h_clip = hidden, fire, max_move, h_clip
        self.split_len, self.max_faces = split_len, max_faces
        self.fc1 = nn.Linear(hidden + 3 + hidden + 1 + 1 + 3, mlp)
        self.fc2 = nn.Linear(mlp, hidden + 3)
        with torch.no_grad():  # starts doing nothing
            self.fc2.weight.zero_()
            self.fc2.bias.zero_()

    def perceive(self, x, h, e, f, border):
        src, dst = e[:, 0], e[:, 1]
        deg = torch.zeros(len(x), 1).index_add(0, dst, torch.ones(len(e), 1))
        nb = torch.cat([x[src] - x[dst], h[src]], 1)
        mean = torch.zeros(len(x), nb.shape[1]).index_add(0, dst, nb) / deg.clamp_min(1)
        return torch.cat([h, mean, deg / 6, border, vertex_normals(x, f)], 1)

    def tick(self, s: Sheets, gen: torch.Generator = None) -> None:
        x, h, e, f, border, offs = s.graph()
        out = self.fc2(torch.relu(self.fc1(self.perceive(x, h, e, f, border))))
        dh, dx = out[:, :self.hidden], out[:, self.hidden:]
        if self.fire < 1:  # each cell updates on its own, at random
            m = (torch.rand(len(x), 1, generator=gen) < self.fire).float()
            dh, dx = dh * m, dx * m
        x = x + self.max_move * torch.tanh(dx)
        h = (h + dh).clamp(-self.h_clip, self.h_clip)
        s.xs = [x[offs[i]:offs[i + 1]] for i in range(len(s.xs))]
        s.hs = [h[offs[i]:offs[i + 1]] for i in range(len(s.hs))]
        for i in range(len(s.fs)):
            s.xs[i], s.hs[i], s.fs[i] = split_long(s.xs[i], s.hs[i], s.fs[i], self.split_len, self.max_faces)


def rollout(nca: GrowSheetNCA, s: Sheets, ticks: int, gen: torch.Generator = None) -> None:
    for _ in range(ticks):
        nca.tick(s, gen)


def tube_points(n: int = 2048, seed: int = 0) -> torch.Tensor:
    """(n, 3) points spread evenly over the open tube."""
    g = torch.Generator().manual_seed(seed)
    a = 2 * math.pi * torch.rand(n, generator=g)
    z = (torch.rand(n, generator=g) - 0.5) * LENGTH
    return torch.stack([RADIUS * torch.cos(a), RADIUS * torch.sin(a), z], 1)


def tube_dist(p: torch.Tensor) -> torch.Tensor:
    """Distance to the open tube (its side only)."""
    dr = p[:, :2].norm(dim=1) - RADIUS
    dz = (p[:, 2].abs() - LENGTH / 2).clamp_min(0)
    return torch.sqrt(dr ** 2 + dz ** 2 + 1e-12)


def centred(x: torch.Tensor, f: np.ndarray) -> torch.Tensor:
    ft = torch.from_numpy(f)
    a, b, c = x[ft[:, 0]], x[ft[:, 1]], x[ft[:, 2]]
    area = 0.5 * torch.linalg.cross(b - a, c - a).norm(dim=1, keepdim=True)
    return x - ((a + b + c) / 3 * area).sum(0) / area.sum().clamp_min(1e-9)


def fit_terms(x: torch.Tensor, f: np.ndarray, pts: torch.Tensor):
    p = centred(x, f)
    return tube_dist(p) ** 2, (torch.cdist(pts, p) ** 2).min(1).values


def loss_fn(s: Sheets, pts: torch.Tensor) -> torch.Tensor:
    return torch.stack([sum(t.mean() for t in fit_terms(x, f, pts)) for x, f in zip(s.xs, s.fs)]).mean()


def measure(s: Sheets, pts: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Per sheet: rmsd = fit error (RMS of both distances, in radii); coverage = share of the tube within 1 spacing
    of a cell (1 when the seam has closed); faces; longest edge; success = fit < FIT_OK and coverage >= COVER_OK."""
    fit, cov, faces, longest = [], [], [], []
    for x, f in zip(s.xs, s.fs):
        on, cover = fit_terms(x, f, pts)
        fit.append((0.5 * (on.mean() + cover.mean())).sqrt() / RADIUS)
        cov.append((cover < 1).float().mean())
        faces.append(len(f))
        e = edges_of(f)
        longest.append((x[e[:, 0]] - x[e[:, 1]]).norm(dim=1).max())
    fit, cov = torch.stack(fit).detach(), torch.stack(cov)
    return {"rmsd": fit, "coverage": cov, "faces": torch.tensor(faces, dtype=torch.float32),
            "longest": torch.stack(longest).detach(), "success": ((fit < FIT_OK) & (cov >= COVER_OK)).float()}


def make_nca(cfg) -> GrowSheetNCA:
    return GrowSheetNCA(int(cfg["hidden"]), int(cfg["mlp"]), float(cfg["fire"]), float(cfg["max_move"]),
                        split_len=float(cfg["split_len"]), max_faces=int(cfg["max_faces"]))


def start(cfg, n, noise, seed) -> Sheets:
    return Sheets.start(n, noise, torch.Generator().manual_seed(seed), int(cfg["hidden"]))
