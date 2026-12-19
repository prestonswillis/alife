"""The triangle sheet, growing as the 3-D mesh does (grow=3).

Two existing pieces put together:
- the 3-D growing mesh (lab/experiments/mesh_grow): its cells' sensing (GrowNCA.perceive: own hidden state; the mean,
  over the cells it shares an edge with, of their offsets from it and their hidden states; how many there are; the
  surface's normal at it), its update (GrowNCA.tick, the plain "move" rule) and its growth (split_long: every edge
  longer than split_len splits at its midpoint, longest first, at most one per triangle a tick, up to max_faces; the
  new cell at the midpoint with the mean hidden state). The one change to split_long: the sheet has an open border,
  so an edge with only one triangle splits that one triangle into two.
- the triangle-lattice sheet (sheet_fold.model): its start (a flat triangle-lattice patch, spacing 1, in z = 0) and
  its score (pair_loss: every pair of cells' distance against the rolled cylinder's).

Each cell carries its place on the full width x length triangle sheet (an address (i, j), as model._coords), which it
never sees: the start patch's 3 x 3 cells sit at i = 0, (width-1)/2, width-1 and j = 0, (length-1)/2, length-1, and a
split's new cell gets the midpoint of its edge's two addresses. The target for a cell is the cylinder at its address.
"""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from .model import kabsch_rmsd, pair_loss


def target_at(a: torch.Tensor, w: int, l: int) -> torch.Tensor:
    """(N, 3): the cylinder at addresses a (N, 2) = (i, j), as model.cylinder on the triangle lattice."""
    u, v = a[:, 0] + a[:, 1] / 2, a[:, 1] * math.sqrt(3) / 2
    ang, r = 2 * math.pi * u / w, w / (2 * math.pi)
    vm = (l - 1) * math.sqrt(3) / 4  # the full sheet's mean v
    return torch.stack([r * torch.cos(ang), r * torch.sin(ang), v - vm], 1)


def patch(w: int, l: int):
    """The 3 x 3 triangle-lattice start: positions (9, 3) flat in z = 0 at spacing 1, centred; addresses (9, 2);
    faces (8, 3)."""
    idx, pos, adr = {}, [], []
    ii, jj = [0, (w - 1) / 2, w - 1], [0, (l - 1) / 2, l - 1]
    for b in range(3):
        for a in range(3):
            idx[a, b] = len(pos)
            pos.append([a + b / 2, b * math.sqrt(3) / 2, 0.0])
            adr.append([ii[a], jj[b]])
    f = []
    for b in range(2):
        for a in range(2):
            f += [[idx[a, b], idx[a + 1, b], idx[a, b + 1]], [idx[a + 1, b], idx[a + 1, b + 1], idx[a, b + 1]]]
    p = torch.tensor(pos)
    return p - p.mean(0), torch.tensor(adr), np.array(f, dtype=np.int64)


def edges_of(f: np.ndarray) -> np.ndarray:
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return np.unique(np.sort(e, 1), axis=0)


def split_long(x: torch.Tensor, h: torch.Tensor, f: np.ndarray, split_len: float, max_faces: int):
    """mesh_grow's split_long (split by length), with border edges allowed: an edge with one triangle splits it."""
    if len(f) + 2 > max_faces:
        return x, h, f
    xd = x.detach().cpu().numpy()
    he = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])  # half-edges, face k's edges at k, k+F, k+2F
    nf = len(f)
    owner = np.tile(np.arange(nf), 3)
    length = np.linalg.norm(xd[he[:, 0]] - xd[he[:, 1]], axis=1)
    twin = {(a, b): i for i, (a, b) in enumerate(he.tolist())}
    ok = length > split_len
    priority = length
    once = np.array([a < b or (b, a) not in twin for a, b in he.tolist()])  # each edge once; a border edge has one half
    cand = np.where(ok & once)[0]
    if len(cand) == 0:
        return x, h, f
    used = np.zeros(nf, bool)
    faces = f.tolist()
    new_pairs = []
    for i in cand[np.argsort(-priority[cand])]:
        a, b = he[i]
        j = twin.get((b, a))
        sides = [(owner[i], (a, b))] + ([(owner[j], (b, a))] if j is not None else [])
        if any(used[fk] for fk, _ in sides):
            continue
        if len(faces) + len(sides) > max_faces:
            break
        for fk, _ in sides:
            used[fk] = True
        m = x.shape[0] + len(new_pairs)
        new_pairs.append((a, b))
        for fk, (p, q) in sides:
            tri = faces[fk]
            r = [v for v in tri if v != p and v != q][0]
            # the triangle (p, q, r) in its own winding order becomes (p, m, r) and (m, q, r)
            k = tri.index(p)
            if tri[(k + 1) % 3] == q:  # winding p -> q -> r
                faces[fk] = [p, m, r]
                faces.append([m, q, r])
            else:  # winding q -> p -> r becomes (q, m, r) and (m, p, r)
                faces[fk] = [m, p, r]
                faces.append([q, m, r])
    if not new_pairs:
        return x, h, f
    pa = torch.tensor([p for p, _ in new_pairs], device=x.device)
    pb = torch.tensor([q for _, q in new_pairs], device=x.device)
    x = torch.cat([x, (x[pa] + x[pb]) / 2])
    h = torch.cat([h, (h[pa] + h[pb]) / 2])
    return x, h, np.array(faces, dtype=np.int64)


class Sheets:
    """n growing sheets, each its own cells and triangles; hs carry each cell's hidden state then its address (the
    last 2 columns, which the network never reads, so a split averages it into the edge's midpoint address)."""

    def __init__(self, xs: List[torch.Tensor], hs: List[torch.Tensor], fs: List[np.ndarray], w: int, l: int):
        self.xs, self.hs, self.fs, self.w, self.l = xs, hs, fs, w, l

    def graph(self):
        offs = np.cumsum([0] + [len(x) for x in self.xs])
        e = np.concatenate([edges_of(f) + o for f, o in zip(self.fs, offs)])
        e = np.concatenate([e, e[:, ::-1]])
        f = np.concatenate([f + o for f, o in zip(self.fs, offs)])
        return torch.cat(self.xs), torch.cat(self.hs), torch.from_numpy(e.copy()), torch.from_numpy(f), offs

    def addr(self, i: int) -> torch.Tensor:
        return self.hs[i][:, -2:]


def vertex_normals(x: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    n = torch.linalg.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
    out = torch.zeros_like(x)
    for k in range(3):
        out = out.index_add(0, f[:, k], n)
    return out / out.norm(dim=1, keepdim=True).clamp_min(1e-6)


class MeshSheetNCA(nn.Module):
    """mesh_grow's GrowNCA (sensing, move rule, splitting by length), on an open sheet."""

    def __init__(self, hidden: int = 16, mlp: int = 128, fire: float = 0.5, max_move: float = 0.6,
                 h_clip: float = 3.0, split_len: float = 2.0, max_faces: int = 512, grad: bool = False):
        super().__init__()
        self.hidden, self.fire, self.max_move, self.h_clip = hidden, fire, max_move, h_clip
        self.split_len, self.max_faces = split_len, max_faces
        # grad: each cell also senses which way each hidden channel rises around it, the mean over its neighbours of
        # (offset to the neighbour) x (the neighbour's channel minus its own): 3 numbers per channel, a gradient
        # (False: only the plain means, as the 3-D mesh)
        self.grad = grad
        self.fc1 = nn.Linear(hidden + 3 + hidden + 1 + 3 + (3 * hidden if grad else 0), mlp)
        self.fc2 = nn.Linear(mlp, hidden + 3)
        with torch.no_grad():  # starts doing nothing
            self.fc2.weight.zero_()
            self.fc2.bias.zero_()

    def perceive(self, x, h, e, f):
        src, dst = e[:, 0], e[:, 1]
        deg = torch.zeros(len(x), 1).index_add(0, dst, torch.ones(len(e), 1))
        nb = torch.cat([x[src] - x[dst], h[src]], 1)
        mean = torch.zeros(len(x), nb.shape[1]).index_add(0, dst, nb) / deg.clamp_min(1)
        parts = [h, mean, deg / 6, vertex_normals(x, f)]
        if self.grad:
            g = ((x[src] - x[dst])[:, :, None] * (h[src] - h[dst])[:, None, :]).reshape(len(e), -1)  # (E, 3 * hidden)
            parts.append(torch.zeros(len(x), g.shape[1]).index_add(0, dst, g) / deg.clamp_min(1))
        return torch.cat(parts, 1)

    def tick(self, s: Sheets, gen: torch.Generator = None) -> None:
        x, ha, e, f, offs = s.graph()
        h, adr = ha[:, :self.hidden], ha[:, self.hidden:]
        out = self.fc2(torch.relu(self.fc1(self.perceive(x, h, e, f))))
        dh, dx = out[:, :self.hidden], out[:, self.hidden:]
        if self.fire < 1:  # each cell updates on its own, at random
            m = (torch.rand(len(x), 1, generator=gen) < self.fire).float()
            dh, dx = dh * m, dx * m
        hn = torch.cat([(h + dh).clamp(-self.h_clip, self.h_clip), adr], 1)
        x = x + self.max_move * torch.tanh(dx)
        s.xs = [x[offs[i]:offs[i + 1]] for i in range(len(s.xs))]
        s.hs = [hn[offs[i]:offs[i + 1]] for i in range(len(s.hs))]
        for i in range(len(s.fs)):
            s.xs[i], s.hs[i], s.fs[i] = split_long(s.xs[i], s.hs[i], s.fs[i], self.split_len, self.max_faces)


def make_nca(cfg) -> MeshSheetNCA:
    return MeshSheetNCA(int(cfg["hidden"]), int(cfg["mlp"]), float(cfg["fire"]), float(cfg["max_move"]),
                        split_len=float(cfg["split_len"]), max_faces=int(cfg["max_faces"]),
                        grad=bool(int(cfg.get("sense_grad", 0))))


def load_seed(nca: MeshSheetNCA, state: dict) -> None:
    """Continue from a checkpoint. If this network senses more (grad), the new inputs' weights start at zero, so it
    begins behaving exactly as the checkpoint did."""
    w = state["fc1.weight"]
    if w.shape[1] < nca.fc1.weight.shape[1]:
        state = dict(state, **{"fc1.weight": torch.cat([w, w.new_zeros(w.shape[0], nca.fc1.weight.shape[1] - w.shape[1])], 1)})
    nca.load_state_dict(state)


def start(cfg, n: int, noise: float, seed: int) -> Sheets:
    w, l, hidden = int(cfg["width"]), int(cfg["length"]), int(cfg["hidden"])
    p, a, f = patch(w, l)
    g = torch.Generator().manual_seed(seed)
    return Sheets([p + noise * torch.randn(p.shape, generator=g) for _ in range(n)],
                  [torch.cat([torch.zeros(len(p), hidden), a], 1) for _ in range(n)], [f.copy() for _ in range(n)], w, l)


def rollout(nca: MeshSheetNCA, s: Sheets, ticks: int, gen: torch.Generator = None) -> None:
    for _ in range(ticks):
        nca.tick(s, gen)


def tube_points(n: int = 2048, seed: int = 0):  # (no point cloud: the score is per cell)
    return None


def loss_fn(s: Sheets, pts=None) -> torch.Tensor:
    return torch.stack([pair_loss(x[None], target_at(s.addr(i), s.w, s.l)[None])
                        for i, x in enumerate(s.xs)]).mean()


def full_target(w: int, l: int) -> torch.Tensor:
    """(w*l, 3): the cylinder at every address of the full sheet (the viewer's pale dots)."""
    i, j = torch.meshgrid(torch.arange(w, dtype=torch.float32), torch.arange(l, dtype=torch.float32), indexing="ij")
    return target_at(torch.stack([i.reshape(-1), j.reshape(-1)], 1), w, l)


@torch.no_grad()
def measure(s: Sheets, pts=None) -> Dict[str, torch.Tensor]:
    """Per sheet, as the fixed sheet's measure: rmsd (Kabsch to the cylinder at the cells' addresses, in radii), seam
    (mean gap from each cell on the edge i = 0 to the nearest cell on the edge i = width-1, in rest spacings; about
    1 when closed), success = rmsd < 0.1 and seam < 1.5; plus triangles and the longest edge."""
    r = s.w / (2 * math.pi)
    rmsd, seam, faces, longest = [], [], [], []
    for k, (x, f) in enumerate(zip(s.xs, s.fs)):
        a = s.addr(k)
        rmsd.append(kabsch_rmsd(x[None], target_at(a, s.w, s.l)[None])[0] / r)
        left, right = x[a[:, 0] < 1e-4], x[a[:, 0] > s.w - 1 - 1e-4]
        seam.append(torch.cdist(left, right).min(1).values.mean())
        faces.append(len(f))
        e = edges_of(f)
        longest.append((x[e[:, 0]] - x[e[:, 1]]).norm(dim=1).max())
    rmsd, seam = torch.stack(rmsd), torch.stack(seam)
    return {"rmsd": rmsd, "seam": seam, "coverage": seam, "faces": torch.tensor(faces, dtype=torch.float32),
            "longest": torch.stack(longest), "success": ((rmsd < 0.1) & (seam < 1.5)).float()}
