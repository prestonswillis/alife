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
import torch.utils.checkpoint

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

    def __init__(self, xs: List[torch.Tensor], hs: List[torch.Tensor], fs: List[np.ndarray], w: int, l: int,
                 cfg: dict = None):
        self.xs, self.hs, self.fs, self.w, self.l = xs, hs, fs, w, l
        self.cfg = cfg or {}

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
        net = lambda x_, h_: self.fc2(torch.relu(self.fc1(self.perceive(x_, h_, e, f))))  # noqa: E731
        if torch.is_grad_enabled() and getattr(self, "checkpoint", False):  # long rollouts: recompute, don't store
            out = torch.utils.checkpoint.checkpoint(net, x, h, use_reentrant=False)
        else:
            out = net(x, h)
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
                  [torch.cat([torch.zeros(len(p), hidden), a], 1) for _ in range(n)], [f.copy() for _ in range(n)], w, l,
                  dict(cfg))


def rollout(nca: MeshSheetNCA, s: Sheets, ticks: int, gen: torch.Generator = None) -> None:
    for _ in range(ticks):
        nca.tick(s, gen)


def tube_points(n: int = 2048, seed: int = 0):  # (no point cloud: the score is per cell)
    return None


def loss_fn(s: Sheets, pts=None) -> torch.Tensor:
    if s.cfg.get("score", "pair") == "plane":
        return torch.stack([plane_loss(x, f, s.cfg) for x, f in zip(s.xs, s.fs)]).mean()
    if s.cfg.get("score", "pair") == "surface":
        return torch.stack([surface_loss(x, f, s.cfg) for x, f in zip(s.xs, s.fs)]).mean()
    return torch.stack([pair_loss(x[None], target_at(s.addr(i), s.w, s.l)[None])
                        for i, x in enumerate(s.xs)]).mean()


def full_target(w: int, l: int) -> torch.Tensor:
    """(w*l, 3): the cylinder at every address of the full sheet (the viewer's pale dots)."""
    i, j = torch.meshgrid(torch.arange(w, dtype=torch.float32), torch.arange(l, dtype=torch.float32), indexing="ij")
    return target_at(torch.stack([i.reshape(-1), j.reshape(-1)], 1), w, l)


@torch.no_grad()
def measure(s: Sheets, pts=None) -> Dict[str, torch.Tensor]:
    if s.cfg.get("score", "pair") in ("plane", "surface"):
        return measure_plane(s)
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


# ---- the plane score (score="plane"): no addresses ------------------------------------------------------------
# Each triangle is scored on lying on the target surface (its corners' and centre's distance to it) facing the
# right way (its normal against the surface's, the same side out everywhere: the sheet's side is chosen once per
# sheet, whichever fits better); coverage asks that every point of the target be near the sheet's surface (so a missing part
# costs something); area asks that the total surface be the target's (so a double wrap costs something). The
# target is the open tube the full triangle sheet rolls into: radius width / 2 pi, length (length-1) sqrt(3)/2.
# The score lines the sheet up with the tube itself, each tick: centred on its area-weighted centre, its longest
# direction (area-weighted principal axis, not differentiated) along the tube's axis. The cells never see this.
_PTS: Dict[tuple, torch.Tensor] = {}


def tube_size(w: int, l: int):
    return w / (2 * math.pi), (l - 1) * math.sqrt(3) / 2


def tube_pts(w: int, l: int, n: int = 2048, seed: int = 0) -> torch.Tensor:
    key = (w, l, n, seed)
    if key not in _PTS:
        r, length = tube_size(w, l)
        g = torch.Generator().manual_seed(seed)
        a = 2 * math.pi * torch.rand(n, generator=g)
        z = (torch.rand(n, generator=g) - 0.5) * length
        _PTS[key] = torch.stack([r * torch.cos(a), r * torch.sin(a), z], 1)
    return _PTS[key]


def _aligned(x: torch.Tensor, ft: torch.Tensor) -> torch.Tensor:
    a, b, c = x[ft[:, 0]], x[ft[:, 1]], x[ft[:, 2]]
    area = 0.5 * torch.linalg.cross(b - a, c - a).norm(dim=1)
    wa = (area / area.sum().clamp_min(1e-9)).detach()
    cen = (a + b + c) / 3
    m = (cen * wa[:, None]).sum(0)
    d = (cen - m).detach()
    cov = (d * wa[:, None]).T @ d
    _, vec = torch.linalg.eigh(cov + 1e-9 * torch.eye(3))  # ascending: the last column is the longest direction
    return (x - m) @ vec


def plane_terms(x: torch.Tensor, f: np.ndarray, w: int, l: int, n_pts: int = 2048):
    r, length = tube_size(w, l)
    ft = torch.from_numpy(f)
    xa = _aligned(x, ft)
    a, b, c = xa[ft[:, 0]], xa[ft[:, 1]], xa[ft[:, 2]]
    cr = torch.linalg.cross(b - a, c - a)
    area = 0.5 * cr.norm(dim=1)
    n = cr / cr.norm(dim=1, keepdim=True).clamp_min(1e-9)
    cen = (a + b + c) / 3

    def d2(p):  # squared distance to the open tube
        rho = p[..., :2].norm(dim=-1)
        dz = (p[..., 2].abs() - length / 2).clamp_min(0)
        return (rho - r) ** 2 + dz ** 2

    pos = (d2(a) + d2(b) + d2(c) + d2(cen)) / 4
    rho = cen[:, :2].norm(dim=1, keepdim=True).clamp_min(1e-6)
    nt = torch.cat([cen[:, :2] / rho, torch.zeros_like(rho)], 1)  # the tube's normal there: straight out
    dot = (n * nt).sum(1)
    wa = area / area.sum().clamp_min(1e-9)
    side = 1.0 if float((wa * dot).sum()) >= 0 else -1.0
    orient = 1 - side * dot
    # coverage against the sheet's surface, not just its cells: cells, triangle centres and edge midpoints
    surf = torch.cat([xa, cen, (a + b) / 2, (b + c) / 2, (c + a) / 2])
    cover = torch.cdist(tube_pts(w, l, n_pts), surf).min(1).values ** 2
    return pos, orient, wa, cover, area.sum() / (2 * math.pi * r * length)


def tube_d2(p: torch.Tensor, w: int, l: int) -> torch.Tensor:
    """Squared distance of points (in the tube's frame) to the open tube."""
    r, length = tube_size(w, l)
    rho = p[..., :2].norm(dim=-1)
    dz = (p[..., 2].abs() - length / 2).clamp_min(0)
    return (rho - r) ** 2 + dz ** 2


def surface_samples(x: torch.Tensor, f: np.ndarray, n: int, gen: torch.Generator = None) -> torch.Tensor:
    """(n, 3) points spread over the sheet's triangles by area (as mesh_grow's): each a fixed blend of its
    triangle's corners, so gradients reach the cells; which triangles are picked is not differentiated."""
    ft = torch.from_numpy(f)
    a, b, c = x[ft[:, 0]], x[ft[:, 1]], x[ft[:, 2]]
    area = 0.5 * torch.linalg.cross(b - a, c - a).norm(dim=1)
    g = gen or torch.Generator().manual_seed(0)
    tri = torch.multinomial(area.detach().clamp_min(1e-12), n, replacement=True, generator=g)
    r1 = torch.rand(n, 1, generator=g).sqrt()
    r2 = torch.rand(n, 1, generator=g)
    return (1 - r1) * a[tri] + r1 * (1 - r2) * b[tri] + r1 * r2 * c[tri]


def surface_loss(x, f, cfg, gen: torch.Generator = None) -> torch.Tensor:
    """score "surface" (mesh_grow's surface score, on the open tube): points spread evenly over the sheet, each one's
    squared distance to the tube, plus each tube point's squared distance to its nearest sheet point. Both counts
    are fixed, so the score doesn't change with how many triangles carry the same surface."""
    w, l, n = int(cfg["width"]), int(cfg["length"]), int(cfg["tube_points"])
    xa = _aligned(x, torch.from_numpy(f))
    s = surface_samples(xa, f, n, gen)
    t = tube_pts(w, l, n)
    with torch.no_grad():
        near = torch.cdist(t, s).argmin(1)
    v = tube_d2(s, w, l).mean() + (t - s[near]).pow(2).sum(1).mean()
    ew, fw = float(cfg.get("edge_w", 0.0)), float(cfg.get("fold_w", 0.0))
    if ew or fw:  # mesh_grow's two penalties against crumpling: stretched links, and more area than the tube's
        ft = torch.from_numpy(f)
        a, b, c = x[ft[:, 0]], x[ft[:, 1]], x[ft[:, 2]]
        e = torch.cat([(b - a).norm(dim=1), (c - b).norm(dim=1), (a - c).norm(dim=1)])
        area = 0.5 * torch.linalg.cross(b - a, c - a).norm(dim=1).sum()
        r, length = tube_size(w, l)
        v = v + ew * torch.relu(e - float(cfg["split_len"])).pow(2).mean()
        v = v + fw * torch.relu(torch.log(area / (2 * math.pi * r * length))).pow(2)
    return v


def plane_loss(x, f, cfg) -> torch.Tensor:
    pos, orient, wa, cover, ar = plane_terms(x, f, int(cfg["width"]), int(cfg["length"]), int(cfg["tube_points"]))
    m = float(cfg.get("cover_margin", 0.0))  # gaps under m are free: coverage then doesn't pay for extra triangles
    if m > 0:
        cover = (cover.clamp_min(1e-12).sqrt() - m).clamp_min(0) ** 2
    return ((wa * pos).sum() + float(cfg["orient_w"]) * (wa * orient).sum() + cover.mean()
            + float(cfg["area_w"]) * (ar - 1) ** 2)


def tear(s: Sheets, i: int, gen: torch.Generator, hops_min: int = 2, hops_max: int = 4) -> None:
    """Tear a corner off sheet i: every cell within k hops (k drawn from hops_min..hops_max) of a random cell on the
    sheet's border goes, with its triangles; what's left is the largest connected piece."""
    x, h, f = s.xs[i], s.hs[i], s.fs[i]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    border = np.unique(u[cnt == 1].ravel())
    if len(border) == 0:
        return
    nb = [[] for _ in range(len(x))]
    for p, q in u:
        nb[p].append(q)
        nb[q].append(p)
    k = int(torch.randint(hops_min, hops_max + 1, (1,), generator=gen))
    start = int(border[int(torch.randint(0, len(border), (1,), generator=gen))])
    gone, front = {start}, [start]
    for _ in range(k):
        front = [q for p in front for q in nb[p] if q not in gone]
        gone.update(front)
    keep = ~np.isin(f, list(gone)).any(1)
    fk = f[keep]
    if len(fk) == 0:
        return
    # the largest connected piece (triangles joined through shared cells)
    parent = list(range(len(x)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for tri in fk:
        ra = find(tri[0])
        for v in tri[1:]:
            rb = find(v)
            if rb != ra:
                parent[rb] = ra
    roots = np.array([find(t[0]) for t in fk])
    vals, counts = np.unique(roots, return_counts=True)
    fk = fk[roots == vals[counts.argmax()]]
    used = np.unique(fk.ravel())
    remap = np.full(len(x), -1, np.int64)
    remap[used] = np.arange(len(used))
    idx = torch.from_numpy(used)
    s.xs[i], s.hs[i], s.fs[i] = x[idx], h[idx], remap[fk]


def train_rollout(nca: MeshSheetNCA, s: Sheets, ticks: int, gen: torch.Generator = None) -> torch.Tensor:
    """One training rollout and its loss. score "pair": as before (rollout, then pair_loss at the last tick).
    score "plane": the plane score at every tick from score_from x ticks on (NCPU scores every frame), and with
    probability heal each sheet has a corner torn off at a random tick in the run's second quarter."""
    cfg = s.cfg
    if cfg.get("score", "pair") not in ("plane", "surface"):
        rollout(nca, s, ticks, gen)
        return loss_fn(s)
    heal = float(cfg.get("heal", 0))
    tear_at = [int(torch.randint(ticks // 4, ticks // 2 + 1, (1,), generator=gen))
               if float(torch.rand(1, generator=gen)) < heal else -1 for _ in s.xs]
    first = int(ticks * float(cfg.get("score_from", 0.5)))
    k = int(cfg.get("bptt", 0))  # >0: the gradient goes back through only the last k ticks
    losses = []
    for t in range(1, ticks + 1):
        if k and t <= ticks - k:
            with torch.no_grad():
                nca.tick(s, gen)
            if t == ticks - k:
                s.xs, s.hs = [x.detach() for x in s.xs], [h.detach() for h in s.hs]
        else:
            nca.tick(s, gen)
        for i, ta in enumerate(tear_at):
            if ta == t:
                tear(s, i, gen, int(cfg["tear_min"]), int(cfg["tear_max"]))
        if t > first and ((ticks - t) % int(cfg.get("score_every", 1)) == 0):  # always including the last tick
            losses.append(loss_fn(s))
    return torch.stack(losses).mean()


@torch.no_grad()
def measure_plane(s: Sheets) -> Dict[str, torch.Tensor]:
    """Per sheet: rmsd = fit error (area-weighted RMS distance of the triangles to the tube, in radii); coverage = share of the tube within 1 spacing of the sheet; orient = how well the triangles face the way the
    tube does (1 = all exactly); area = total area / the tube's; success = fit < 0.1 and coverage >= 0.95."""
    cfg = s.cfg
    w, l = int(cfg["width"]), int(cfg["length"])
    r, _ = tube_size(w, l)
    out = {k: [] for k in ("rmsd", "coverage", "orient", "area", "faces", "longest")}
    for x, f in zip(s.xs, s.fs):
        pos, orient, wa, cover, ar = plane_terms(x, f, w, l, int(cfg["tube_points"]))
        out["rmsd"].append(float((wa * pos).sum().sqrt()) / r)
        out["coverage"].append(float((cover.sqrt() < 1).float().mean()))
        out["orient"].append(float(1 - (wa * orient).sum()))
        out["area"].append(float(ar))
        out["faces"].append(len(f))
        e = edges_of(f)
        out["longest"].append(float((x[e[:, 0]] - x[e[:, 1]]).norm(dim=1).max()))
    m = {k: torch.tensor(v, dtype=torch.float32) for k, v in out.items()}
    m["seam"] = m["coverage"]
    m["success"] = ((m["rmsd"] < 0.1) & (m["coverage"] >= 0.95)).float()
    return m
