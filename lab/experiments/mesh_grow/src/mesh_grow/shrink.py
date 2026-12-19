"""A teacher path for growth: fit the target directly, then shrink the fitted mesh to a seed by local rules, and
record its shape on the way down. Reversed, the path shows a growing mesh a shape for every size it passes through.

The shrink is local: each cell moves toward the mean of its mesh neighbours (smoothing), and the shortest edges
merge their two cells (the mirror of growth's split of its longest edges). Smoothing goes
along the surface, so parts that are close in space but not on the surface (an arm and the torso) never merge: thin
parts retract first.

    python3 -m mesh_grow.shrink TARGET.obj OUT.pt
"""
from __future__ import annotations

import sys
from typing import Dict, List, Tuple

import numpy as np
import torch

from .model import Batch, Target, crumple_terms, edges_of, is_closed, split_long, surface_samples, surface_terms, centred


def direct_fit(t: Target, max_faces: int = 2048, split_len: float = 1.0, iters: int = 1200, per_tick: int = 24,
               edge_weight: float = 0.05, area_weight: float = 0.1, seed: int = 0) -> Tuple[torch.Tensor, np.ndarray]:
    """The closed mesh fitted straight to the target (no NCA): from the prism, splitting as growth does, with the
    training loss."""
    torch.manual_seed(seed)
    b = Batch.start(1, True, max_faces, 0.05, torch.Generator().manual_seed(4242), 1)
    x, f = b.xs[0].clone(), b.fs[0]
    x.requires_grad_(True)
    opt = torch.optim.Adam([x], lr=0.05)
    g = torch.Generator().manual_seed(seed + 1)
    for it in range(iters):
        if it % 10 == 0 and len(f) < max_faces:
            with torch.no_grad():
                x2, _, f = split_long(x.detach(), torch.zeros(len(x), 1), f, split_len, max_faces, per_tick)
            x = x2.clone().requires_grad_(True)
            opt = torch.optim.Adam([x], lr=0.05)
        out, back = surface_terms(x, f, t, g)
        e, a = crumple_terms(x, f, split_len)
        loss = out.mean() + back.mean() + edge_weight * e + area_weight * a
        opt.zero_grad()
        loss.backward()
        opt.step()
    return centred(x.detach(), f), f


def _neighbours(f: np.ndarray, n: int) -> List[set]:
    nb = [set() for _ in range(n)]
    for a, b in edges_of(f):
        nb[a].add(b)
        nb[b].add(a)
    return nb


def _area(x: np.ndarray, f: np.ndarray) -> float:
    a, b, c = x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())


def remove_degree3(x: np.ndarray, f: np.ndarray, min_faces: int):
    """Remove cells with exactly 3 neighbours, each replacing its 3 triangles with the one across them (kept closed:
    skipped when that triangle already exists). Returns the new x, f (cells renumbered) and how many it removed."""
    nb = _neighbours(f, len(x))
    faces = [tuple(t) for t in f.tolist()]
    alive = np.ones(len(faces), bool)
    sets = {frozenset(t) for t in faces}
    used = np.zeros(len(x), bool)
    owner = [[] for _ in range(len(x))]
    for i, t in enumerate(faces):
        for v in t:
            owner[v].append(i)
    new, removed, count = [], np.zeros(len(x), bool), len(faces)
    for v in range(len(x)):
        if len(nb[v]) != 3 or used[v] or count - 2 < min_faces or len(owner[v]) != 3:
            continue
        ring = set(nb[v])
        if frozenset(ring) in sets or any(used[u] for u in ring):
            continue
        nxt = {}
        for i in owner[v]:
            t = faces[i]
            k = t.index(v)
            nxt[t[(k + 1) % 3]] = t[(k + 2) % 3]  # the edge across v, in the triangle's winding
        p0 = next(iter(nxt))
        tri = (p0, nxt[p0], nxt[nxt[p0]])
        for i in owner[v]:
            alive[i] = False
        new.append(tri)
        sets.add(frozenset(tri))
        used[v] = removed[v] = True
        for u in ring:
            used[u] = True
        count -= 2
    if not new:
        return x, f, 0
    f2 = np.array([faces[i] for i in range(len(faces)) if alive[i]] + new, dtype=np.int64)
    live = np.unique(f2)
    remap = -np.ones(len(x), np.int64)
    remap[live] = np.arange(len(live))
    return x[live], remap[f2], len(new)


def collapse_shortest(x: np.ndarray, f: np.ndarray, k: int, min_faces: int):
    """Merge the two cells of up to k of the shortest edges (each cell's neighbourhood once per pass), keeping the
    mesh closed: an edge merges only if its cells share exactly the two neighbours across it (the link condition)
    and both have more than 3 neighbours. Returns the new x, f (cells renumbered) and how many merged."""
    nb = _neighbours(f, len(x))
    e = edges_of(f)
    length = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
    used = np.zeros(len(x), bool)
    alias = np.arange(len(x))
    faces, done = len(f), 0
    for i in np.argsort(length):
        if done >= k or faces - 2 < min_faces:
            break
        a, b = e[i]
        if used[a] or used[b] or len(nb[a] & nb[b]) != 2 or len(nb[a]) <= 3 or len(nb[b]) <= 3:
            continue
        for v in nb[a] | nb[b] | {a, b}:
            used[v] = True  # its neighbourhood changes: leave it to the next pass
        x[a] = (x[a] + x[b]) / 2
        alias[b] = a
        faces -= 2
        done += 1
    f2 = alias[f]
    keep = (f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 2] != f2[:, 0])
    f2 = f2[keep]
    live = np.unique(f2)
    remap = -np.ones(len(x), np.int64)
    remap[live] = np.arange(len(live))
    return x[live], remap[f2], done


def shrink_path(x: torch.Tensor, f: np.ndarray, k: int = 12, lam: float = 0.02, min_faces: int = 8,
                samples: int = 2048, every: int = 32, max_steps: int = 5000, meshes: dict = None) -> Dict[int, torch.Tensor]:
    """{faces: (samples, 3) centred surface points} of the shrinking mesh, each time its triangle count falls past a
    multiple of `every` (and at the start and the end). Each step smooths once (each cell toward its neighbours'
    mean), merges up to k of the shortest edges, and rescales the mesh so each triangle keeps its starting mean
    area: the mesh gets smaller only as it loses triangles, as growth gets bigger only as it gains them."""
    x = x.numpy().astype(np.float64).copy()
    per_face = _area(x, f) / len(f)
    path: Dict[int, torch.Tensor] = {}
    g = torch.Generator().manual_seed(0)

    def record():
        xt = torch.from_numpy(x).float()
        path[len(f)] = surface_samples(centred(xt, f), f, samples, g)
        if meshes is not None:  # the meshes themselves too, for checking
            meshes[len(f)] = (centred(xt, f), f.copy())

    record()
    for _ in range(max_steps):
        if len(f) <= min_faces:
            break
        nb = _neighbours(f, len(x))
        x = x + lam * (np.stack([x[list(s)].mean(0) for s in nb]) - x)
        before = len(f)
        x, f, done = collapse_shortest(x, f, k, min_faces)
        x, f, gone = remove_degree3(x, f, min_faces)
        done += gone
        c = x.mean(0)
        x = c + (x - c) * np.sqrt(per_face * len(f) / max(_area(x, f), 1e-12))
        if before // every != len(f) // every or len(f) <= min_faces or done == 0:
            record()
        if done == 0:
            break  # nothing left that can merge without breaking the mesh
    assert is_closed(f), "the shrink broke the mesh"
    return path


def main():
    target, out = sys.argv[1], sys.argv[2]
    t = Target(target)
    x, f = direct_fit(t)
    path = shrink_path(x, f)
    torch.save({"target": target, "path": path}, out)
    sizes = sorted(path)
    print(f"direct fit: {len(f)} triangles; shrink path: {len(path)} stages, {sizes[0]}..{sizes[-1]} triangles")


if __name__ == "__main__":
    main()
