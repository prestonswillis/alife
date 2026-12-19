"""A neural cellular automaton that folds a flat sheet of cells into a cylinder in 3-D.

The sheet is a W x L lattice of identical cells. Each cell has a 3-D position and a hidden state, and runs the
same small network every tick. With sense="neighbours" a cell sees its own state and, for each of its 8 lattice
neighbours, where that neighbour is relative to it (a 3-D offset), its hidden state, and whether it exists (cells on
the sheet's edges have missing neighbours). With sense="self" (the control) it sees only its own hidden state.
It never sees its absolute position or its lattice coordinates, so any shape has to come from what it senses.

The target: the sheet rolled about its L axis so its two long edges meet, a cylinder of circumference W (radius
W / 2 pi, rest spacing 1). The loss compares every pair of cells' distance with the cylinder's, so it doesn't care
where the cylinder ends up or how it is turned.
"""
from __future__ import annotations

import math
import os
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

# Each cell's neighbours, as (di, dj) steps on the sheet's (w, l) array.
#   square: the 8 around it (4 sides at distance 1, 4 diagonals at sqrt 2).
#   triangular: 6, all at distance 1. Cell (i, j) sits at (i + j/2, j sqrt(3)/2) on the flat sheet, a
#   parallelogram of equilateral triangles; its neighbours are (i +- 1, j), (i, j +- 1), (i + 1, j - 1), (i - 1, j + 1).
LATTICES = {
    "square": [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)],
    "triangular": [(-1, 0), (1, 0), (0, -1), (0, 1), (1, -1), (-1, 1)],
}
DIRS = LATTICES["square"]


def _check(lattice: str) -> str:
    if lattice not in LATTICES:
        raise ValueError(f"lattice must be one of {', '.join(LATTICES)}, not {lattice}")
    return lattice


def _coords(w: int, l: int, lattice: str):
    """Each cell's flat-sheet coordinates: u across the width (wraps around the cylinder), v along its axis."""
    i = torch.arange(w, dtype=torch.float32)[:, None].expand(w, l)
    j = torch.arange(l, dtype=torch.float32)[None, :].expand(w, l)
    if _check(lattice) == "triangular":
        return i + j / 2, j * math.sqrt(3) / 2
    return i, j


def flat_sheet(n: int, w: int, l: int, noise: float, gen: torch.Generator, lattice: str = "square") -> torch.Tensor:
    """(n, w, l, 3): the flat sheet in the z = 0 plane, centred, each position jittered by `noise` (all 3 axes)."""
    if _check(lattice) == "square":  # (unchanged, so square runs replay bit for bit)
        i = torch.arange(w, dtype=torch.float32) - (w - 1) / 2
        j = torch.arange(l, dtype=torch.float32) - (l - 1) / 2
        x = torch.stack([i[:, None].expand(w, l), j[None, :].expand(w, l), torch.zeros(w, l)], -1)
    else:
        u, v = _coords(w, l, lattice)
        x = torch.stack([u - u.mean(), v - v.mean(), torch.zeros(w, l)], -1)
    return x.expand(n, w, l, 3) + noise * torch.randn(n, w, l, 3, generator=gen)


def cylinder(w: int, l: int, lattice: str = "square") -> torch.Tensor:
    """(w, l, 3): the target, the flat sheet rolled about its axis: a cell at u goes to angle 2 pi u / w on a
    circle of circumference w, at height v. The two long edges meet."""
    r = w / (2 * math.pi)
    u, v = _coords(w, l, lattice)
    a = 2 * math.pi * u / w
    return torch.stack([r * torch.cos(a), r * torch.sin(a), v - v.mean()], -1)


def links(x: torch.Tensor, lattice: str = "square") -> torch.Tensor:
    """(n, k): every neighbour link's length divided by its rest length (1 = unstretched), each link once."""
    rest = {(1, 0): 1.0, (0, 1): 1.0, (1, 1): math.sqrt(2), (1, -1): math.sqrt(2)} if lattice == "square" \
        else {(1, 0): 1.0, (0, 1): 1.0, (1, -1): 1.0}
    out = []
    w, l = x.shape[1], x.shape[2]
    for (di, dj), r in rest.items():
        a = x[:, max(0, -di):w - max(0, di), max(0, -dj):l - max(0, dj)]
        b = x[:, max(0, -di) + di:w - max(0, di) + di, max(0, -dj) + dj:l - max(0, dj) + dj]
        out.append(((b - a).norm(dim=-1) / r).reshape(x.shape[0], -1))
    return torch.cat(out, 1)


# The mesh edges `hold="edges"` keeps at rest length 1: the square's 4 sides (its diagonals stay free, so a
# square can still shear into a rhombus) and all of the triangular lattice's edges (a triangle can't change shape).
EDGES = {"square": [(1, 0), (0, 1)], "triangular": [(1, 0), (0, 1), (1, -1)]}
HOLDS = ("none", "edges")


def hold_lengths(x: torch.Tensor, lattice: str, sweeps: int = 20, relax: float = 1.5) -> torch.Tensor:
    """Pull every mesh edge (EDGES) back toward rest length 1, as a cloth simulation does. The edges of one
    direction and one parity share no cell, so each such set is corrected at once (both ends moved along the edge
    by half its error, over-relaxed by `relax`), and the next set starts from the result (Gauss-Seidel). After a
    tick of a trained rule's moves, edges are within about 1% (square) to 6% (triangular, worst links) of rest.
    Differentiable, so training sees it as part of the world."""
    w, l = x.shape[1], x.shape[2]
    sets = []
    for di, dj in EDGES[lattice]:
        ia, ja = slice(max(0, -di), w - max(0, di)), slice(max(0, -dj), l - max(0, dj))
        ib, jb = slice(ia.start + di, ia.stop + di), slice(ja.start + dj, ja.stop + dj)
        # parity along the edge's direction (by i when it steps in i, else by j), so no two edges in a set touch
        k = torch.arange(ia.start, ia.stop)[:, None] if di else torch.arange(ja.start, ja.stop)[None, :]
        k = k.expand(ia.stop - ia.start, ja.stop - ja.start).to(x.device)
        pad_a = (0, 0, ja.start, l - ja.stop, ia.start, w - ia.stop)
        pad_b = (0, 0, jb.start, l - jb.stop, ib.start, w - ib.stop)
        for par in (0, 1):
            sets.append((ia, ja, ib, jb, ((k % 2) == par).float()[None, ..., None], pad_a, pad_b))
    for _ in range(sweeps):
        for ia, ja, ib, jb, m, pad_a, pad_b in sets:
            d = x[:, ib, jb] - x[:, ia, ja]
            n = d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            c = (relax * 0.5) * (n - 1) / n * d * m
            x = x + F.pad(c, pad_a) - F.pad(c, pad_b)
    return x


def _shift(t: torch.Tensor, di: int, dj: int) -> torch.Tensor:
    """t[:, i + di, j + dj] for a (n, w, l, c) tensor, zero outside the sheet."""
    p = F.pad(t, (0, 0, 1, 1, 1, 1))
    w, l = t.shape[1], t.shape[2]
    return p[:, 1 + di:1 + di + w, 1 + dj:1 + dj + l]


class FoldNCA(nn.Module):
    def __init__(self, hidden: int = 16, mlp: int = 128, sense: str = "neighbours", fire: float = 0.5,
                 max_move: float = 0.6, h_clip: float = 3.0, lattice: str = "square", hold: str = "none"):
        super().__init__()
        if sense not in ("neighbours", "self"):
            raise ValueError(f"sense must be neighbours or self, not {sense}")
        self.hidden, self.sense, self.fire, self.max_move, self.h_clip = hidden, sense, fire, max_move, h_clip
        self.lattice, self.dirs = _check(lattice), LATTICES[lattice]
        if hold not in HOLDS:
            raise ValueError(f"hold must be one of {', '.join(HOLDS)}, not {hold}")
        self.hold = hold
        n_in = hidden + (len(self.dirs) * (3 + hidden + 1) if sense == "neighbours" else 0)
        self.fc1 = nn.Linear(n_in, mlp)
        self.fc2 = nn.Linear(mlp, hidden + 3)
        with torch.no_grad():  # starts doing nothing: the sheet stays flat until it learns to move
            self.fc2.weight.zero_()
            self.fc2.bias.zero_()

    def perceive(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if self.sense == "self":
            return h
        ones = torch.ones_like(x[..., :1])
        parts = [h]
        for di, dj in self.dirs:
            m = _shift(ones, di, dj)  # 1 where the neighbour exists
            parts += [(_shift(x, di, dj) - x) * m, _shift(h, di, dj), m]
        return torch.cat(parts, -1)

    def forward(self, x: torch.Tensor, h: torch.Tensor, gen: torch.Generator = None):
        out = self.fc2(F.relu(self.fc1(self.perceive(x, h))))
        dh, dx = out[..., :self.hidden], out[..., self.hidden:]
        if self.fire < 1:  # each cell updates on its own, at random (no global clock)
            m = (torch.rand(x.shape[:-1] + (1,), generator=gen, device=x.device) < self.fire).float()
            dh, dx = dh * m, dx * m
        x = x + self.max_move * torch.tanh(dx)
        if self.hold == "edges":  # the sheet can bend but its edges can't stretch
            x = hold_lengths(x, self.lattice)
        h = (h + dh).clamp(-self.h_clip, self.h_clip)
        return x, h


def rollout(nca: FoldNCA, x0: torch.Tensor, ticks: int, gen: torch.Generator = None, keep: bool = False):
    x, h = x0, torch.zeros(x0.shape[:-1] + (nca.hidden,), device=x0.device)
    xs = [x] if keep else None
    for _ in range(ticks):
        x, h = nca(x, h, gen)
        if keep:
            xs.append(x)
    return (x, h, xs) if keep else (x, h)


def pair_loss(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared gap between every pair of cells' distance and the target's: blind to where the shape is and
    how it is turned (and to mirror images, which are cylinders too)."""
    n = x.shape[0]
    p = x.reshape(n, -1, 3)
    t = target.reshape(1, -1, 3).to(x.device)
    return ((torch.cdist(p, p) - torch.cdist(t, t)) ** 2).mean()


def kabsch_rmsd(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """(n,): RMS distance from each sheet to the target after the best rotation (mirror allowed) and shift."""
    n = x.shape[0]
    p = x.reshape(n, -1, 3).double()
    t = target.reshape(1, -1, 3).double().to(x.device).expand_as(p)
    p, t = p - p.mean(1, keepdim=True), t - t.mean(1, keepdim=True)
    u, _, vt = torch.linalg.svd(p.transpose(1, 2) @ t)
    rot = u @ vt  # orthogonal; mirror allowed
    return ((p @ rot - t) ** 2).sum(-1).mean(1).sqrt().float()


def measure(x: torch.Tensor, w: int, l: int, lattice: str = "square") -> Dict[str, torch.Tensor]:
    """Per sheet: rmsd (Kabsch, in units of the cylinder radius), seam (mean gap between the two long edges'
    matching cells, in rest spacings; 1 when closed), and success: rmsd < 0.1 and seam < 1.5."""
    r = w / (2 * math.pi)
    rmsd = kabsch_rmsd(x, cylinder(w, l, lattice)) / r
    seam = (x[:, 0] - x[:, -1]).norm(dim=-1).mean(-1)
    return {"rmsd": rmsd, "seam": seam, "success": ((rmsd < 0.1) & (seam < 1.5)).float()}


# ---- A scanned shape as the target (target=<path to an .obj>) ----
# The sheet has no labelled place on a scan, so the loss is a Chamfer distance: every cell to its nearest point of
# the scan, and every scan point to its nearest cell. The scan is centred, scaled so its surface area equals the
# flat sheet's, and turned so its height runs along the sheet's width (x).
_SCANS: Dict[tuple, torch.Tensor] = {}


def scan_target(path: str, w: int, l: int, lattice: str, n: int = 1536, seed: int = 0) -> torch.Tensor:
    """(n, 3): points spread evenly over the scan's surface (area-weighted, fixed seed)."""
    key = (os.path.abspath(path), w, l, lattice, n, seed)
    if key not in _SCANS:
        v, f = [], []
        for line in open(path):
            if line.startswith("v "):
                v.append([float(t) for t in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(p.split("/")[0]) - 1 for p in line.split()[1:]]
                f += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
        v, f = torch.tensor(v, dtype=torch.float64), torch.tensor(f)
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        area = 0.5 * torch.linalg.cross(b - a, c - a).norm(dim=1)
        g = torch.Generator().manual_seed(seed)
        tri = torch.multinomial(area, n, replacement=True, generator=g)
        r1, r2 = torch.rand(n, 1, generator=g, dtype=torch.float64).sqrt(), torch.rand(n, 1, generator=g, dtype=torch.float64)
        p = (1 - r1) * a[tri] + r1 * (1 - r2) * b[tri] + r1 * r2 * c[tri]
        u, vv = _coords(w, l, lattice)
        flat_area = float(w * l) * (math.sqrt(3) / 2 if lattice == "triangular" else 1.0)
        p = (p - p.mean(0)) * math.sqrt(flat_area / float(area.sum()))
        p = p[:, [1, 0, 2]]  # the scan's up (y) along the sheet's width (x)
        _SCANS[key] = p.float()
    return _SCANS[key]


def _nearest_sq(x: torch.Tensor, pts: torch.Tensor):
    """Squared distance from every cell to its nearest scan point, and from every scan point to its nearest cell,
    with the sheet centred (where it ends up doesn't matter; how it is turned does)."""
    n = x.shape[0]
    p = x.reshape(n, -1, 3)
    p = p - p.mean(1, keepdim=True)
    q = pts.to(x.device)
    chunk = max(1, int(2e8 // max(1, p.shape[1] * q.shape[0])))  # sheets at a time, so a big sheet fits in memory
    a, b = [], []
    for k in range(0, n, chunk):
        d = torch.cdist(p[k:k + chunk], q[None].expand(min(chunk, n - k), -1, -1)) ** 2
        a.append(d.min(2).values)
        b.append(d.min(1).values)
    return torch.cat(a), torch.cat(b)  # (n, cells), (n, points)


def chamfer_loss(x: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    a, b = _nearest_sq(x, pts)
    return a.mean() + b.mean()


def scan_scale(pts: torch.Tensor) -> float:
    """The scan's size: RMS distance of its points from its centre (its radius of gyration)."""
    return float(pts.pow(2).sum(1).mean().sqrt())


# "Fitted": within 1.5x of the best fit any sheet of these cells reaches when its positions are optimised directly
# (0.047 for the 00249_35 scan on the 24 x 16 triangular sheet; a flat sheet is at 0.244).
FIT_OK = 0.07


def measure_scan(x: torch.Tensor, pts: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Per sheet: rmsd = fit error, the RMS of both nearest distances, in units of the scan's size (so it reads
    like the cylinder's shape error); coverage = share of scan points within 1 spacing of a cell; seam = mean
    nearest distance from the scan to the sheet, in spacings; success = fit error < FIT_OK."""
    a, b = _nearest_sq(x, pts)
    rmsd = (0.5 * (a.mean(1) + b.mean(1))).sqrt() / scan_scale(pts)
    return {"rmsd": rmsd, "seam": b.sqrt().mean(1), "coverage": (b < 1).float().mean(1),
            "success": (rmsd < FIT_OK).float()}
