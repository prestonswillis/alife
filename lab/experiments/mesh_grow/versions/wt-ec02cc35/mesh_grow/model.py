"""A neural CA on a closed triangle mesh that grows by splitting its stretched edges, shaping itself into a cylinder.

The mesh starts as a small triangular prism (6 vertices, 8 triangles, closed). Every vertex is a cell with a 3-D
position and a hidden state, and runs the same small network every tick. A cell senses its own hidden state and,
over the vertices it shares an edge with: the mean of their offsets from it and of their hidden states, how many
there are, and the mesh's normal at the cell (from its triangles). It never sees its absolute position or the target.

Growth is not learned directly: after the cells move, every edge longer than `split_len` is split at its midpoint
(the edge's two triangles become four, so the mesh stays closed with no cracks), until the mesh has `max_faces`
triangles. The network decides only how cells move, so the mesh grows where it is stretched. The new cell starts
at the midpoint with the mean of the two ends' hidden states, so training's gradients pass through the split.

With grow=False (the control) nothing splits: the mesh starts as the prism already subdivided to max_faces.

The target: a closed cylinder with flat caps, radius 24 / 2 pi, length 15 (the sheet-fold cylinder, capped).
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

RADIUS, LENGTH = 24 / (2 * math.pi), 15.0


# ---- meshes ---------------------------------------------------------------------------------------------------
def prism(r: float = 0.75, h: float = 1.3) -> Tuple[np.ndarray, np.ndarray]:
    """A triangular prism along z, centred: 6 vertices, 8 outward-facing triangles. With the defaults every edge
    (sides 1.3, side diagonals 1.84) is under the split length."""
    a = np.array([math.pi / 2 + k * 2 * math.pi / 3 for k in range(3)])
    ring = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    v = np.concatenate([np.c_[ring, np.full(3, -h / 2)], np.c_[ring, np.full(3, h / 2)]])
    f = [[0, 2, 1], [3, 4, 5]]  # bottom (facing -z), top (facing +z)
    for k in range(3):
        b0, b1, t0, t1 = k, (k + 1) % 3, k + 3, (k + 1) % 3 + 3
        f += [[b0, b1, t1], [b0, t1, t0]]
    return v.astype(np.float32), np.array(f, dtype=np.int64)


def subdivide(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Each triangle into 4 (its edges' midpoints), the mesh staying closed."""
    mid: Dict[Tuple[int, int], int] = {}
    v = list(v)

    def m(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid:
            mid[k] = len(v)
            v.append((v[a] + v[b]) / 2)
        return mid[k]
    out = []
    for a, b, c in f:
        ab, bc, ca = m(a, b), m(b, c), m(c, a)
        out += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
    return np.array(v, dtype=np.float32), np.array(out, dtype=np.int64)


def start_mesh(grow: bool, max_faces: int) -> Tuple[np.ndarray, np.ndarray]:
    v, f = prism()
    if not grow:
        while len(f) * 4 <= max_faces:
            v, f = subdivide(v, f)
    return v, f


def edges_of(f: np.ndarray) -> np.ndarray:
    """(E, 2) each undirected edge once."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return np.unique(np.sort(e, 1), axis=0)


def is_closed(f: np.ndarray) -> bool:
    """Every edge in exactly two triangles, once each way round (a closed, consistently oriented mesh)."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    fwd = {tuple(x) for x in e.tolist()}
    return len(fwd) == len(e) and all((b, a) in fwd for a, b in fwd)


def split_long(x: torch.Tensor, h: torch.Tensor, f: np.ndarray, split_len: float, max_faces: int,
               per_tick: int = 0, copy_k: int = 0, bend: float = 0.0, min_len: float = 0.0,
               max_len: float = 0.0):
    """Split edges longer than split_len, longest first, at most one per triangle this tick, until max_faces;
    per_tick > 0: at most that many edges this tick (so growth is spread over the run); copy_k > 0: the new cell's
    first copy_k hidden channels are copied from the edge's first endpoint instead of averaged; bend > 0: split by
    bending instead (an edge whose two triangles meet at more than `bend` degrees from flat, if longer than min_len;
    or any edge longer than max_len), sharpest bend first. Returns the new x, h (the new cells appended: midpoint position, mean hidden state) and faces."""
    if len(f) + 2 > max_faces:
        return x, h, f
    xd = x.detach().cpu().numpy()
    he = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])  # half-edges, face k's edges at k, k+F, k+2F
    nf = len(f)
    owner = np.tile(np.arange(nf), 3)
    length = np.linalg.norm(xd[he[:, 0]] - xd[he[:, 1]], axis=1)
    twin = {(a, b): i for i, (a, b) in enumerate(he.tolist())}
    if bend > 0:  # split where the surface bends: the angle between the edge's two triangles' normals
        n = np.cross(xd[f[:, 1]] - xd[f[:, 0]], xd[f[:, 2]] - xd[f[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
        tw = np.array([twin[(b, a)] for a, b in he.tolist()])
        angle = np.degrees(np.arccos(np.clip((n[owner] * n[owner[tw]]).sum(1), -1, 1)))
        ok = ((angle > bend) & (length > min_len)) | (length > max_len)
        priority = angle + 1e3 * (length > max_len)  # an over-long edge first, then the sharpest bends
    else:
        ok = length > split_len
        priority = length
    cand = np.where(ok & (he[:, 0] < he[:, 1]))[0]
    if len(cand) == 0:
        return x, h, f
    used = np.zeros(nf, bool)
    faces = f.tolist()
    new_pairs = []
    for i in cand[np.argsort(-priority[cand])]:
        a, b = he[i]
        j = twin[(b, a)]
        fa, fb = owner[i], owner[j]
        if used[fa] or used[fb]:
            continue
        if len(faces) + 2 > max_faces or (per_tick and len(new_pairs) >= per_tick):
            break
        used[fa] = used[fb] = True
        m = x.shape[0] + len(new_pairs)
        new_pairs.append((a, b))
        for fk, (p, q) in ((fa, (a, b)), (fb, (b, a))):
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
    hm = (h[pa] + h[pb]) / 2
    if copy_k:  # a tag inherited from one parent: patches with sharp borders, as cell lineages
        hm = torch.cat([h[pa][:, :copy_k], hm[:, copy_k:]], 1)
    h = torch.cat([h, hm])
    return x, h, np.array(faces, dtype=np.int64)


# ---- several meshes at once, as one graph ---------------------------------------------------------------------
class Batch:
    """n meshes (each its own vertex count and faces) whose cells are stacked in one (N, 3) / (N, hidden) tensor."""

    def __init__(self, xs: List[torch.Tensor], hs: List[torch.Tensor], fs: List[np.ndarray]):
        self.xs, self.hs, self.fs = xs, hs, fs

    @staticmethod
    def start(n: int, grow: bool, max_faces: int, noise: float, gen: torch.Generator, hidden: int) -> "Batch":
        v, f = start_mesh(grow, max_faces)
        v = torch.from_numpy(v)
        xs = [v + noise * torch.randn(v.shape, generator=gen) for _ in range(n)]
        return Batch(xs, [torch.zeros(len(v), hidden) for _ in range(n)], [f.copy() for _ in range(n)])

    def graph(self):
        """Stacked x, h; directed edges (src, dst) both ways; faces in stacked indices; each cell's mesh."""
        offs = np.cumsum([0] + [len(x) for x in self.xs])
        e = np.concatenate([edges_of(f) + o for f, o in zip(self.fs, offs)])
        f = np.concatenate([f + o for f, o in zip(self.fs, offs)])
        e = np.concatenate([e, e[:, ::-1]])
        mesh = np.concatenate([np.full(len(x), i) for i, x in enumerate(self.xs)])
        return torch.cat(self.xs), torch.cat(self.hs), torch.from_numpy(e.copy()), torch.from_numpy(f), offs, mesh

    def unstack(self, x: torch.Tensor, h: torch.Tensor, offs) -> None:
        self.xs = [x[offs[i]:offs[i + 1]] for i in range(len(self.xs))]
        self.hs = [h[offs[i]:offs[i + 1]] for i in range(len(self.hs))]


def vertex_normals(x: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """(N, 3) unit normals: the sum of each vertex's triangles' (area-weighted) normals."""
    n = torch.linalg.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
    out = torch.zeros_like(x)
    for k in range(3):
        out = out.index_add(0, f[:, k], n)
    return out / out.norm(dim=1, keepdim=True).clamp_min(1e-6)


# ---- the network ----------------------------------------------------------------------------------------------
class GrowNCA(nn.Module):
    def __init__(self, hidden: int = 16, mlp: int = 128, fire: float = 0.5, max_move: float = 0.6,
                 h_clip: float = 3.0, split_len: float = 2.0, max_faces: int = 512, grow: bool = True,
                 split_per_tick: int = 0, body_map: int = 0, copy_tags: bool = False,
                 split_bend: float = 0.0, split_min: float = 0.0, split_max: float = 0.0,
                 control: str = "move", relax_iters: int = 10, morph_channels: int = 0, morph_spread: float = 0.0,
                 morph_leak: float = 0.0, morph_steps: int = 4, momentum: float = 0.0, pos_smooth: float = 0.0,
                 shape_leak: float = 0.0, shape_iters: int = 10, shape_gain: float = 4.0,
                 shape_scale: float = 0.0):
        super().__init__()
        self.body_map = body_map  # the first body_map hidden channels are an inherited address: never updated
        self.copy_tags = copy_tags  # True: a split's new cell copies one parent's address instead of averaging
        self.split_bend, self.split_min, self.split_max = split_bend, split_min, split_max  # 0: split by length
        # control "move": each cell moves itself (as before); "length": each cell sets the length it wants its edges
        # to have (its last hidden channel: rest length exp(channel)), and the mesh then relaxes to those lengths;
        # "bend": each cell sets how sharply the surface folds at it (its last hidden channel), and the mesh relaxes
        # to those folds while its edges grow on a fixed schedule (cells choose the shape, not the size)
        self.control, self.relax_iters = control, relax_iters
        # morphogens: the last morph_channels hidden channels follow fixed physics before the rule runs each tick:
        # morph_steps times move morph_spread of the way to their neighbours' mean, then fade by morph_leak
        self.morph_channels, self.morph_spread, self.morph_leak, self.morph_steps = (
            morph_channels, morph_spread, morph_leak, morph_steps)
        # motion smoothing (control "move"): momentum > 0 gives each cell a leaky velocity, v <- m*v + (1-m)*move,
        # x <- x + v (kept in 3 extra columns after the hidden channels, which the rule neither reads nor writes, so
        # splits average it like the rest); pos_smooth moves each cell that share of the way to its neighbours' mean
        self.momentum, self.pos_smooth = momentum, pos_smooth
        # shape_leak > 0: a leaky integrator of shape. Each cell keeps an offset d from its neighbours' mean
        # (3 extra columns, like the velocity): d <- (1 - shape_leak) * d + shape_leak * shape_gain * move, on the ticks the cell
        # updates. Positions then relax (shape_iters sweeps) toward x - mean(neighbours) = d, keeping each mesh's
        # centre fixed. d settles at shape_gain x the rule's move (up to 2.4) for a steady rule, so the shape settles too; the mesh can't slide.
        self.shape_leak, self.shape_iters, self.shape_gain = shape_leak, shape_iters, shape_gain
        # shape_scale > 0: the gain shrinks as the mesh grows, shape_gain * (8 / triangles) ** shape_scale, because an
        # offset from the neighbours' mean is magnified across a large mesh (0: a fixed gain, as before)
        self.shape_scale = shape_scale
        self.hidden, self.fire, self.max_move, self.h_clip = hidden, fire, max_move, h_clip
        self.split_len, self.max_faces, self.grow = split_len, max_faces, grow
        self.split_per_tick = split_per_tick  # 0: no limit (as before)
        self.fc1 = nn.Linear(hidden + 3 + hidden + 1 + 3, mlp)
        self.fc2 = nn.Linear(mlp, hidden + 3)
        with torch.no_grad():  # starts doing nothing
            self.fc2.weight.zero_()
            self.fc2.bias.zero_()

    def perceive(self, x, h, e, f):
        src, dst = e[:, 0], e[:, 1]
        deg = torch.zeros(len(x), 1).index_add(0, dst, torch.ones(len(e), 1))
        nb = torch.cat([x[src] - x[dst], h[src]], 1)
        mean = torch.zeros(len(x), nb.shape[1]).index_add(0, dst, nb) / deg.clamp_min(1)
        return torch.cat([h, mean, deg / 6, vertex_normals(x, f)], 1)

    def tick(self, b: Batch, gen: torch.Generator = None) -> None:
        x, h, e, f, offs, _ = b.graph()
        v = None
        if self.momentum:
            v = h[:, self.hidden:] if h.shape[1] > self.hidden else torch.zeros(len(x), 3)
            h = h[:, :self.hidden]
        if self.shape_leak:  # starts holding the starting shape: d = its own offsets from the neighbours' mean
            v = h[:, self.hidden:] if h.shape[1] > self.hidden else x - nb_mean(x, e)
            h = h[:, :self.hidden]
        if self.morph_channels:
            h = morphogens(h, e, self.morph_channels, self.morph_spread, self.morph_leak, self.morph_steps)
        out = self.fc2(torch.relu(self.fc1(self.perceive(x, h, e, f))))
        dh, dx = out[:, :self.hidden], out[:, self.hidden:]
        if self.body_map:
            dh = torch.cat([torch.zeros_like(dh[:, :self.body_map]), dh[:, self.body_map:]], 1)
        m = None
        if self.fire < 1:  # each cell updates on its own, at random
            m = (torch.rand(len(x), 1, generator=gen) < self.fire).float()
            dh, dx = dh * m, dx * m
        hn = (h + dh).clamp(-self.h_clip, self.h_clip)
        if self.control == "length":
            x = relax_to_lengths(x, e[e[:, 0] < e[:, 1]], hn[:, -1], self.relax_iters)
        elif self.control == "bend":
            full = self.grow and all(len(fi) + 2 > self.max_faces for fi in b.fs)
            x = relax_to_bends(x, e[e[:, 0] < e[:, 1]], f, torch.tanh(hn[:, -1]),
                               (0.8 if full else 1.1) * self.split_len, self.relax_iters)
        else:
            move = self.max_move * torch.tanh(dx)
            if self.shape_leak:
                # a cell leaks only on the ticks it updates, so a steady rule gives a steady offset
                lk = self.shape_leak * (m if m is not None else 1)
                gain = self.shape_gain
                if self.shape_scale:
                    gain = gain * torch.cat([torch.full((len(xi), 1), (8 / len(fi)) ** self.shape_scale)
                                             for xi, fi in zip(b.xs, b.fs)])
                v = (1 - lk) * v + lk * gain * move
                x = relax_to_offsets(x, e, v, offs, self.shape_iters)
                move = torch.zeros_like(x)
            elif v is not None:
                v = self.momentum * v + (1 - self.momentum) * move
                move = v
            x = x + move
            if self.pos_smooth:
                src, dst = e[:, 0], e[:, 1]
                deg = torch.zeros(len(x), 1).index_add(0, dst, torch.ones(len(e), 1)).clamp_min(1)
                x = x + self.pos_smooth * (torch.zeros_like(x).index_add(0, dst, x[src]) / deg - x)
        if v is not None:
            hn = torch.cat([hn, v], 1)
        b.unstack(x, hn, offs)
        if self.grow:
            for i in range(len(b.fs)):
                b.xs[i], b.hs[i], b.fs[i] = split_long(b.xs[i], b.hs[i], b.fs[i], self.split_len, self.max_faces,
                                                           self.split_per_tick,
                                                           self.body_map if self.copy_tags else 0,
                                                           self.split_bend, self.split_min, self.split_max)


def nb_mean(x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    src, dst = e[:, 0], e[:, 1]
    deg = torch.zeros(len(x), 1).index_add(0, dst, torch.ones(len(e), 1)).clamp_min(1)
    return torch.zeros_like(x).index_add(0, dst, x[src]) / deg


def relax_to_offsets(x: torch.Tensor, e: torch.Tensor, d: torch.Tensor, offs, iters: int = 10,
                     step: float = 0.5) -> torch.Tensor:
    """Sweeps moving each cell halfway to (its neighbours' mean + d), then putting each mesh's centre back where it
    was: the mesh takes the shape the offsets d describe, without sliding. Linear, so the gradient stays bounded."""
    centre = [x[offs[i]:offs[i + 1]].mean(0) for i in range(len(offs) - 1)]
    for _ in range(iters):
        x = x + step * (nb_mean(x, e) + d - x)
        x = torch.cat([x[offs[i]:offs[i + 1]] - x[offs[i]:offs[i + 1]].mean(0) + centre[i]
                       for i in range(len(offs) - 1)])
    return x


def morphogens(h: torch.Tensor, e: torch.Tensor, k: int, spread: float, leak: float, steps: int) -> torch.Tensor:
    """The last k hidden channels spread to neighbours (each of `steps` substeps moves `spread` of the way to the
    neighbours' mean) and then fade (times 1 - leak). The rule writes into them like any channel: it is the source."""
    src, dst = e[:, 0], e[:, 1]
    deg = torch.zeros(len(h), 1).index_add(0, dst, torch.ones(len(e), 1)).clamp_min(1)
    m = h[:, -k:]
    for _ in range(steps if spread else 0):
        mean = torch.zeros_like(m).index_add(0, dst, m[src]) / deg
        m = m + spread * (mean - m)
    m = m * (1 - leak)
    return torch.cat([h[:, :-k], m], 1)


def relax_to_lengths(x: torch.Tensor, e: torch.Tensor, ell: torch.Tensor, iters: int = 10,
                     step: float = 0.5) -> torch.Tensor:
    """Move the cells so each edge (a, b) nears its rest length exp((ell_a + ell_b) / 2): each sweep, every edge
    pulls or pushes its two ends half the gap along it, averaged over a cell's edges (Jacobi; differentiable)."""
    a, b = e[:, 0], e[:, 1]
    rest = torch.exp((ell[a] + ell[b]) / 2)
    deg = torch.zeros(len(x), 1).index_add(0, a, torch.ones(len(e), 1)).index_add(0, b, torch.ones(len(e), 1))
    for _ in range(iters):
        d = x[b] - x[a]
        length = d.norm(dim=1, keepdim=True).clamp_min(1e-6)
        corr = (length - rest[:, None]) / length * d * 0.5
        move = torch.zeros_like(x).index_add(0, a, corr).index_add(0, b, -corr)
        x = x + step * move / deg.clamp_min(1)
    return x


def relax_to_bends(x: torch.Tensor, e: torch.Tensor, f: torch.Tensor, kappa: torch.Tensor, rest: float,
                   iters: int = 10, step: float = 0.5) -> torch.Tensor:
    """Each sweep: every edge pulls or pushes its ends toward length `rest` (as relax_to_lengths), then every cell
    moves along its surface normal toward its fold: its height above the mean of its neighbours, kappa (-1..1) times
    its mean edge length (positive: pointing out). A cell's move is matched by its neighbours moving the other way
    (shared equally), so folding reshapes the mesh without inflating it. Differentiable; the normals and edge spans
    are taken as constants in the backward pass (through them the gradient blows up over many sweeps)."""
    a, b = e[:, 0], e[:, 1]
    ones = torch.ones(len(e), 1)
    deg = torch.zeros(len(x), 1).index_add(0, a, ones).index_add(0, b, ones).clamp_min(1)
    for _ in range(iters):
        d = x[b] - x[a]
        length = d.norm(dim=1, keepdim=True).clamp_min(1e-6)
        corr = (length - rest) / length * d * 0.5
        x = x + step * torch.zeros_like(x).index_add(0, a, corr).index_add(0, b, -corr) / deg
        mean = (torch.zeros_like(x).index_add(0, a, x[b]).index_add(0, b, x[a])) / deg
        span = (torch.zeros(len(x), 1).index_add(0, a, length).index_add(0, b, length) / deg).detach()
        n = vertex_normals(x, f).detach()
        height = ((x - mean) * n).sum(1, keepdim=True)
        dn = 0.5 * step * (kappa[:, None] * span - height) * n
        share = dn / deg
        x = x + dn - torch.zeros_like(x).index_add(0, b, share[a]).index_add(0, a, share[b])
    return x


def rollout(nca: GrowNCA, b: Batch, ticks: int, gen: torch.Generator = None, keep: bool = False):
    frames = [([x.detach().clone() for x in b.xs], [f.copy() for f in b.fs])] if keep else None
    for _ in range(ticks):
        nca.tick(b, gen)
        if keep:
            frames.append(([x.detach().clone() for x in b.xs], [f.copy() for f in b.fs]))
    return frames


# ---- the target and the fit -----------------------------------------------------------------------------------
def cylinder_sdf(p: torch.Tensor, r: float = RADIUS, length: float = LENGTH) -> torch.Tensor:
    """Signed distance to a closed cylinder along z (negative inside)."""
    dr = p[:, :2].norm(dim=1) - r
    dz = p[:, 2].abs() - length / 2
    outside = torch.stack([dr.clamp_min(0), dz.clamp_min(0)], 1).norm(dim=1)
    return outside + torch.maximum(dr, dz).clamp_max(0)


def cylinder_points(n: int = 2048, seed: int = 0, r: float = RADIUS, length: float = LENGTH) -> torch.Tensor:
    """(n, 3) points spread evenly over the closed cylinder's surface (side and caps by area)."""
    g = torch.Generator().manual_seed(seed)
    side, cap = 2 * math.pi * r * length, math.pi * r * r
    k_side = int(round(n * side / (side + 2 * cap)))
    a = 2 * math.pi * torch.rand(n, generator=g)
    z = (torch.rand(k_side, generator=g) - 0.5) * length
    pts_side = torch.stack([r * torch.cos(a[:k_side]), r * torch.sin(a[:k_side]), z], 1)
    k = n - k_side
    rr = r * torch.rand(k, generator=g).sqrt()
    zc = torch.where(torch.rand(k, generator=g) < 0.5, -length / 2, length / 2)
    pts_cap = torch.stack([rr * torch.cos(a[k_side:]), rr * torch.sin(a[k_side:]), zc], 1)
    return torch.cat([pts_side, pts_cap])


# ---- a scanned shape as the target (target=<path to an .obj>) -------------------------------------------------
# Scaled so its surface area equals the cylinder's (452), centred on its area-weighted centre, its up (the scan's
# y) along z, the prism's axis. Distance to it is measured to dense points spread over its surface.
_SCANS: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = {}


def scan_points(path: str, n_dense: int = 8192, n_cover: int = 2048, seed: int = 0):
    """(dense, cover): points spread evenly over the scan's surface (area-weighted, fixed seed)."""
    key = (os.path.abspath(path), n_dense, n_cover, seed)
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
        n = n_dense + n_cover
        tri = torch.multinomial(area, n, replacement=True, generator=g)
        r1 = torch.rand(n, 1, generator=g, dtype=torch.float64).sqrt()
        r2 = torch.rand(n, 1, generator=g, dtype=torch.float64)
        p = (1 - r1) * a[tri] + r1 * (1 - r2) * b[tri] + r1 * r2 * c[tri]
        centre = ((a + b + c) / 3 * area[:, None]).sum(0) / area.sum()
        target_area = 2 * math.pi * RADIUS * LENGTH + 2 * math.pi * RADIUS ** 2
        p = ((p - centre) * math.sqrt(target_area / float(area.sum())))[:, [0, 2, 1]]  # scan up (y) -> z
        p = p.float()
        _SCANS[key] = (p[:n_dense], p[n_dense:])
    return _SCANS[key]


class Target:
    """What the mesh is shaped to: the capped cylinder (default) or a scan. dots: points to draw; size: the
    length the fit error is measured in (the cylinder's radius, or the scan's radius of gyration)."""

    def __init__(self, target: str = "cylinder", points: int = 2048):
        self.name = target
        if target == "cylinder":
            self.cover = cylinder_points(points)
            self.dense = None
            self.size = RADIUS
        else:
            self.dense, self.cover = scan_points(target, n_cover=points)
            self.size = float(self.cover.pow(2).sum(1).mean().sqrt())

    def on_sq(self, p: torch.Tensor) -> torch.Tensor:
        """Each cell's squared distance to the target's surface."""
        if self.dense is None:
            return cylinder_sdf(p) ** 2
        return (torch.cdist(p, self.dense) ** 2).min(1).values


def centred(x: torch.Tensor, f: np.ndarray) -> torch.Tensor:
    """The mesh moved so its surface's area-weighted centre is at the origin (where it ends up doesn't matter)."""
    ft = torch.from_numpy(f)
    a, b, c = x[ft[:, 0]], x[ft[:, 1]], x[ft[:, 2]]
    area = 0.5 * torch.linalg.cross(b - a, c - a).norm(dim=1, keepdim=True)
    centre = ((a + b + c) / 3 * area).sum(0) / area.sum().clamp_min(1e-9)
    return x - centre


def fit_terms(x: torch.Tensor, f: np.ndarray, pts):
    """Squared distances: each cell to the target's surface (the cylinder's signed distance, or the nearest of a
    scan's dense points), and each target point to its nearest cell (so every part of it is covered). pts: a
    Target, or (as before) the cylinder's points."""
    t = pts if isinstance(pts, Target) else None
    p = centred(x, f)
    on = t.on_sq(p) if t is not None else cylinder_sdf(p) ** 2
    cover = (torch.cdist(t.cover if t is not None else pts, p) ** 2).min(1).values
    return on, cover


def loss_fn(b: Batch, pts) -> torch.Tensor:
    return torch.stack([sum(t.mean() for t in fit_terms(x, f, pts)) for x, f in zip(b.xs, b.fs)]).mean()


FIT_OK = 0.1  # "shaped": fit error under 0.1 radii (as the sheet's "folded" cylinder error)


def measure(b: Batch, pts: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Per mesh: fit = RMS of both distances, in radii (a scan: in its size); faces; success = fit < FIT_OK; the
    longest edge."""
    size = pts.size if isinstance(pts, Target) else RADIUS
    fit, faces, longest = [], [], []
    for x, f in zip(b.xs, b.fs):
        on, cover = fit_terms(x, f, pts)
        fit.append((0.5 * (on.mean() + cover.mean())).sqrt() / size)
        faces.append(len(f))
        e = edges_of(f)
        longest.append((x[e[:, 0]] - x[e[:, 1]]).norm(dim=1).max())
    fit = torch.stack(fit).detach()
    return {"rmsd": fit, "faces": torch.tensor(faces, dtype=torch.float32), "success": (fit < FIT_OK).float(),
            "longest": torch.stack(longest).detach()}


# ---- scoring the mesh's surface against the target's (score="surface") ------------------------------------------
# The cells alone say nothing about the triangles between them: a spike between two well-placed cells, or a big
# triangle skipping a gap, costs nothing. These measure the generated surface itself.
SURFACE_SAMPLES = 4096


def surface_samples(x: torch.Tensor, f: np.ndarray, n: int = SURFACE_SAMPLES, gen: torch.Generator = None):
    """(n, 3) points spread over the mesh's triangles by area. Each is a fixed blend of its triangle's corners, so
    gradients reach the cells; which triangles are picked is not differentiated."""
    ft = torch.from_numpy(f)
    a, b, c = x[ft[:, 0]], x[ft[:, 1]], x[ft[:, 2]]
    area = 0.5 * torch.linalg.cross(b - a, c - a).norm(dim=1)
    g = gen or torch.Generator().manual_seed(0)
    tri = torch.multinomial(area.detach().clamp_min(1e-12), n, replacement=True, generator=g)
    r1 = torch.rand(n, 1, generator=g).sqrt()
    r2 = torch.rand(n, 1, generator=g)
    return (1 - r1) * a[tri] + r1 * (1 - r2) * b[tri] + r1 * r2 * c[tri]


@torch.no_grad()
def nearest(a: torch.Tensor, b: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """For each row of a, the index of its nearest row of b, found in blocks (no gradient kept)."""
    return torch.cat([torch.cdist(a[k:k + chunk], b).argmin(1) for k in range(0, len(a), chunk)])


def surface_terms(x: torch.Tensor, f: np.ndarray, t: "Target", gen: torch.Generator = None):
    """Squared distances, both ways: each sample of the mesh's surface to the target's surface, and each target
    point to the mesh's surface (its nearest sample). The nearest partners are found without a gradient, then the
    distance to them is taken with one: the same gradient as a minimum over all distances, in a fraction of the
    memory (no all-pairs table is kept for the backward pass)."""
    p = centred(x, f)
    s = surface_samples(p, f, gen=gen)
    dense = t.dense if t.dense is not None else None
    if dense is None:
        out = cylinder_sdf(s) ** 2
    else:
        out = (s - dense[nearest(s, dense)]).pow(2).sum(1)
    back = (t.cover - s[nearest(t.cover, s)]).pow(2).sum(1)
    return out, back


def surface_loss(b: Batch, t: "Target", gen: torch.Generator = None, edge_weight: float = 0.0,
                 area_weight: float = 0.0, split_len: float = 2.0) -> torch.Tensor:
    """The two surface distances, plus (when weighted) two penalties against a crumpled, stretched mesh:
    edge: the mean squared excess of each edge over split_len (stretched links); area: the squared log of the
    mesh's area over the target's, when larger (folds)."""
    out = []
    for x, f in zip(b.xs, b.fs):
        v = sum(u.mean() for u in surface_terms(x, f, t, gen))
        if edge_weight:
            v = v + edge_weight * crumple_terms(x, f, split_len)[0]
        if area_weight:
            v = v + area_weight * crumple_terms(x, f, split_len)[1]
        out.append(v)
    return torch.stack(out).mean()


TARGET_AREA = 2 * math.pi * RADIUS * LENGTH + 2 * math.pi * RADIUS ** 2  # both targets are scaled to it


def crumple_terms(x: torch.Tensor, f: np.ndarray, split_len: float):
    """(edge penalty, area penalty): mean relu(edge − split_len)², and relu(log(area / target area))²."""
    ft = torch.from_numpy(f)
    a, b, c = x[ft[:, 0]], x[ft[:, 1]], x[ft[:, 2]]
    e = torch.cat([(b - a).norm(dim=1), (c - b).norm(dim=1), (a - c).norm(dim=1)])
    area = 0.5 * torch.linalg.cross(b - a, c - a).norm(dim=1).sum()
    return torch.relu(e - split_len).pow(2).mean(), torch.relu(torch.log(area / TARGET_AREA)).pow(2)


def mesh_area(x: torch.Tensor, f: np.ndarray) -> torch.Tensor:
    ft = torch.from_numpy(f)
    a, b, c = x[ft[:, 0]], x[ft[:, 1]], x[ft[:, 2]]
    return 0.5 * torch.linalg.cross(b - a, c - a).norm(dim=1).sum()


def teacher_loss(b: Batch, path: Dict[int, torch.Tensor], gen: torch.Generator = None, n: int = 1024) -> torch.Tensor:
    """How far each mesh is from the teacher's shape at its own size: the symmetric squared distance between points
    on its surface and the teacher path's points at the nearest triangle count (both centred)."""
    sizes = np.array(sorted(path))
    out = []
    for x, f in zip(b.xs, b.fs):
        ref = path[int(sizes[np.abs(sizes - len(f)).argmin()])][:n]
        s = surface_samples(centred(x, f), f, n, gen)
        a = (s - ref[nearest(s, ref)]).pow(2).sum(1).mean()
        c = (ref - s[nearest(ref, s)]).pow(2).sum(1).mean()
        out.append(a + c)
    return torch.stack(out).mean()


def winding(points: torch.Tensor, v: torch.Tensor, f: torch.Tensor, chunk: int = 64, fchunk: int = 4096) -> torch.Tensor:
    """(P,) generalised winding number of a closed mesh at each point: about 1 inside, 0 outside. Worked in
    blocks of `chunk` points x `fchunk` triangles, summed as it goes, so memory stays small (a few MB a block)
    even for a scan's ~50,000 triangles."""
    out = torch.zeros(len(points), dtype=points.dtype)
    for k in range(0, len(points), chunk):
        q = points[k:k + chunk, None, :]
        acc = torch.zeros(len(q), dtype=points.dtype)
        for j in range(0, len(f), fchunk):
            fj = f[j:j + fchunk]
            a, b, c = v[fj[:, 0]][None] - q, v[fj[:, 1]][None] - q, v[fj[:, 2]][None] - q
            la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
            det = (a * torch.linalg.cross(b, c, dim=-1)).sum(-1)
            den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
            acc += (2 * torch.atan2(det, den)).sum(-1)
        out[k:k + chunk] = acc / (4 * math.pi)
    return out


_VOLUME: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = {}


def target_volume(t: "Target", n: int = 12000, seed: int = 0):
    """Fixed probe points over a box 30% larger than the target, and which are inside it."""
    key = (t.name, n, seed)
    if key not in _VOLUME:
        lo, hi = t.cover.min(0).values, t.cover.max(0).values
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * 1.3
        g = torch.Generator().manual_seed(seed)
        q = mid + (2 * torch.rand(n, 3, generator=g) - 1) * half
        if t.dense is None:
            inside = cylinder_sdf(q) < 0
        else:
            v, f = scan_mesh(t.name)
            inside = winding(q.double(), v.double(), f).abs() > 0.5  # either way the scan faces
        _VOLUME[key] = (q, inside)
    return _VOLUME[key]


def scan_mesh(path: str):
    """The scan's own mesh, moved and scaled exactly as its points are."""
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
    centre = ((a + b + c) / 3 * area[:, None]).sum(0) / area.sum()
    target_area = 2 * math.pi * RADIUS * LENGTH + 2 * math.pi * RADIUS ** 2
    return ((v - centre) * math.sqrt(target_area / float(area.sum())))[:, [0, 2, 1]].float(), f


def measure_surface(b: Batch, t: "Target", volume: bool = False) -> Dict[str, torch.Tensor]:
    """Per mesh, in units of the target's size: rmsd = surface fit (RMS of both surface distances), p95 = the
    95th percentile of all of them (the worst parts), success = surface fit < FIT_OK; with volume=True also iou,
    the share of volume the mesh and the target have in common. Plus faces, the longest edge, and cell_fit, the
    cells-only fit (the score="cells" measure) for comparison."""
    fit, p95, iou = [], [], []
    for x, f in zip(b.xs, b.fs):
        out, back = surface_terms(x, f, t)
        fit.append((0.5 * (out.mean() + back.mean())).sqrt() / t.size)
        p95.append(torch.cat([out, back]).sqrt().quantile(0.95) / t.size)
        if volume:
            q, inside = target_volume(t)
            mine = winding(q, centred(x, f).detach(), torch.from_numpy(f)).abs() > 0.5
            iou.append((inside & mine).sum().float() / (inside | mine).sum().clamp_min(1).float())
    cells = measure(b, t)
    area = torch.stack([mesh_area(x, f) for x, f in zip(b.xs, b.fs)]).detach() / TARGET_AREA
    res = {"rmsd": torch.stack(fit).detach(), "p95": torch.stack(p95).detach(), "faces": cells["faces"], "area": area,
           "longest": cells["longest"], "cell_fit": cells["rmsd"]}
    res["success"] = (res["rmsd"] < FIT_OK).float()
    if volume:
        res["iou"] = torch.stack(iou)
    return res
