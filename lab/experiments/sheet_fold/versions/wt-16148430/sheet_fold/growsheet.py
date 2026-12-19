"""The cylinder sheet, growing (grow=2): the fixed sheet's own code (FoldNCA, its 8 neighbour slots, pair_loss),
on a sheet that starts as 3 x 3 cells and grows to the full width x length by inserting rows and columns.

Each column has an address u (0 .. width-1) and each row an address v (0 .. length-1), the cell's place on the
full sheet; the cells never see them. The start is columns u = 0, width/2, width-1 and rows v = 0, length/2,
length-1, laid flat with spacing 1 like flat_sheet. After every tick, wherever two neighbouring columns (rows) are
still more than one address apart and the links between them are longer than split_len on average, a column (row)
is inserted halfway between their addresses, its cells placed and given hidden states by linear interpolation. So a
sheet grows where it is stretched, and once every address is filled it is the fixed sheet. The loss is pair_loss
against the cylinder's cells at the sheet's addresses: every pair of cells' distance against the target's.
"""
from __future__ import annotations

from typing import Dict, List

import torch

from .model import FoldNCA, cylinder, flat_sheet, kabsch_rmsd, pair_loss


class GrowingSheet:
    def __init__(self, x: torch.Tensor, h: torch.Tensor, u: List[int], v: List[int]):
        self.x, self.h, self.u, self.v = x, h, u, v  # x (1, w, l, 3), h (1, w, l, hidden)


def start(cfg, n: int, noise: float, seed: int) -> List[GrowingSheet]:
    w, l = int(cfg["width"]), int(cfg["length"])
    u, v = [0, w // 2, w - 1], [0, l // 2, l - 1]
    x = flat_sheet(n, 3, 3, noise, torch.Generator().manual_seed(seed), cfg.get("lattice", "square"))
    return [GrowingSheet(x[i:i + 1], torch.zeros(1, 3, 3, int(cfg["hidden"])), list(u), list(v)) for i in range(n)]


def _insert(x: torch.Tensor, h: torch.Tensor, addr: List[int], dim: int, split_len: float):
    """Insert a column (dim=1) or row (dim=2) in every gap whose addresses are 2 or more apart and whose links are
    on average longer than split_len."""
    gap = (x.narrow(dim, 1, x.shape[dim] - 1) - x.narrow(dim, 0, x.shape[dim] - 1)).norm(dim=-1)
    mean = gap.mean(dim=3 - dim)[0]  # (gaps,)
    xs, hs, out = [], [], [addr[0]]
    xs.append(x.narrow(dim, 0, 1))
    hs.append(h.narrow(dim, 0, 1))
    for k in range(len(addr) - 1):
        a, b = addr[k], addr[k + 1]
        if b - a >= 2 and float(mean[k]) > split_len:
            m = (a + b) // 2
            t = (m - a) / (b - a)
            xa, xb, ha, hb = x.narrow(dim, k, 1), x.narrow(dim, k + 1, 1), h.narrow(dim, k, 1), h.narrow(dim, k + 1, 1)
            xs.append(xa + t * (xb - xa))
            hs.append(ha + t * (hb - ha))
            out.append(m)
        xs.append(x.narrow(dim, k + 1, 1))
        hs.append(h.narrow(dim, k + 1, 1))
        out.append(b)
    if len(out) == len(addr):
        return x, h, addr
    return torch.cat(xs, dim), torch.cat(hs, dim), out


def tick(nca: FoldNCA, s: GrowingSheet, split_len: float, gen: torch.Generator = None) -> None:
    s.x, s.h = nca(s.x, s.h, gen)
    s.x, s.h, s.u = _insert(s.x, s.h, s.u, 1, split_len)
    s.x, s.h, s.v = _insert(s.x, s.h, s.v, 2, split_len)


def rollout(nca: FoldNCA, sheets: List[GrowingSheet], ticks: int, split_len: float, gen: torch.Generator = None):
    for _ in range(ticks):
        for s in sheets:
            tick(nca, s, split_len, gen)


def target_of(cfg, s: GrowingSheet) -> torch.Tensor:
    t = cylinder(int(cfg["width"]), int(cfg["length"]), cfg.get("lattice", "square"))
    return t[s.u][:, s.v]


def loss_fn(cfg, sheets: List[GrowingSheet]) -> torch.Tensor:
    return torch.stack([pair_loss(s.x, target_of(cfg, s)) for s in sheets]).mean()


def measure(cfg, sheets: List[GrowingSheet]) -> Dict[str, torch.Tensor]:
    """Per sheet: rmsd (Kabsch to the cylinder's cells at its addresses, in radii), seam (mean gap between the two
    long edges, in spacings), size (share of the full sheet's cells grown), success: grown to full size, rmsd < 0.1
    and seam < 1.5 (the fixed sheet's "folded")."""
    import math
    w, l = int(cfg["width"]), int(cfg["length"])
    r = w / (2 * math.pi)
    rmsd = torch.stack([kabsch_rmsd(s.x, target_of(cfg, s))[0] / r for s in sheets])
    seam = torch.stack([(s.x[0, 0] - s.x[0, -1]).norm(dim=-1).mean() for s in sheets]).detach()
    size = torch.tensor([len(s.u) * len(s.v) / (w * l) for s in sheets])
    return {"rmsd": rmsd.detach(), "seam": seam, "size": size,
            "success": ((rmsd < 0.1) & (seam < 1.5) & (size >= 1)).float()}
