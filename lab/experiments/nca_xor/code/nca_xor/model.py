"""A neural cellular automaton (NCA) that computes XOR on its own, with no medium.

A 64x64 periodic grid of identical cells, each running the same small network. Three site channels mark where
inputs A, B and output P are; a value channel holds A's and B's bits at their sites. The cells talk only through
their hidden state. P's logit is hidden channel 0 averaged over P's 3x3 window and the last steps.
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

CASES = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.float32)  # (A, B)
CASE_IDS = ["00", "01", "10", "11"]
N_IN = 4  # site A, site B, site P, value (bits at A's and B's sites)
# The resistive switch's fixed layout on 64x64 (excitable_ca.routing.fixed_sites): P at the centre, A 28 cells
# to its left on the same row, B 3 rows off that line. The curriculum trains on it first, then on random layouts.
FIXED_64 = ((32, 4), (29, 16), (32, 32))


def _pad(x: torch.Tensor) -> torch.Tensor:
    return F.pad(x, (1, 1, 1, 1), mode="circular")


class NCA(nn.Module):
    def __init__(self, hidden: int = 16, mlp: int = 96, h_clip: float = 3.0, init_std: float = 0.0):
        super().__init__()
        self.hidden, self.h_clip = hidden, h_clip
        sx = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
        lap = torch.tensor([[0.05, 0.2, 0.05], [0.2, -1.0, 0.2], [0.05, 0.2, 0.05]])
        ident = torch.tensor([[0.0, 0, 0], [0, 1, 0], [0, 0, 0]])
        self.register_buffer("kernels", torch.stack([ident, sx, sx.t(), lap]).unsqueeze(1))
        n = (N_IN + hidden) * 4
        self.fc1 = nn.Conv2d(n, mlp, 1)
        self.fc2 = nn.Conv2d(mlp, hidden, 1)
        with torch.no_grad():  # init_std 0: the usual all-zero last layer; > 0: small random, so cells react to
            self.fc2.bias.zero_()  # their neighbours from the first step and A's and B's effect can reach P
            if init_std > 0:
                self.fc2.weight.normal_(0.0, init_std)
            else:
                self.fc2.weight.zero_()

    def perceive(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        return F.conv2d(_pad(x.reshape(b * c, 1, h, w)), self.kernels).view(b, c * 4, h, w)

    def forward(self, inputs: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        h = h + self.fc2(F.relu(self.fc1(self.perceive(torch.cat([inputs, h], dim=1)))))
        return h.clamp(-self.h_clip, self.h_clip)


def site(pos: torch.Tensor, size: int) -> torch.Tensor:
    """(B, 1, H, W): 1 on the 3x3 window around each position (periodic)."""
    m = torch.zeros(pos.shape[0], 1, size, size, device=pos.device)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            m[torch.arange(pos.shape[0]), 0, (pos[:, 0] + dy) % size, (pos[:, 1] + dx) % size] = 1.0
    return m


def torus_dist(a: torch.Tensor, b: torch.Tensor, size: int) -> torch.Tensor:
    d = (a - b).abs()
    d = torch.minimum(d, size - d)
    return d.float().norm(dim=-1)


def layouts(n: int, size: int, gen: torch.Generator, min_sep: float = 8.0) -> torch.Tensor:
    """(n, 3, 2) random positions of A, B, P on the torus, pairwise at least min_sep apart."""
    out = []
    while len(out) < n:
        p = torch.randint(0, size, (3, 2), generator=gen)
        if min(torus_dist(p[i:i + 1], p[j:j + 1], size).item() for i, j in ((0, 1), (0, 2), (1, 2))) >= min_sep:
            out.append(p)
    return torch.stack(out)


def fixed_layout(n: int, size: int) -> torch.Tensor:
    """(n, 3, 2) copies of the fixed layout, scaled to the grid."""
    return (torch.tensor(FIXED_64) * size // 64).unsqueeze(0).repeat(n, 1, 1)


def episodes(lay: torch.Tensor, size: int, device):
    """Every layout with all four cases: inputs (4n, 4, H, W), targets (4n,), P positions, case index."""
    n = lay.shape[0]
    lay = lay.to(device)
    lay4 = lay.repeat_interleave(4, dim=0)
    bits = CASES.to(device).repeat(n, 1)
    sa, sb, sp = site(lay4[:, 0], size), site(lay4[:, 1], size), site(lay4[:, 2], size)
    value = sa * bits[:, 0].view(-1, 1, 1, 1) + sb * bits[:, 1].view(-1, 1, 1, 1)
    inputs = torch.cat([sa, sb, sp, value], dim=1)
    target = (bits[:, 0] != bits[:, 1]).float()
    return inputs, target, lay4[:, 2], torch.arange(4, device=device).repeat(n)


def rollout(nca, inputs: torch.Tensor, p_site: torch.Tensor, steps: int, tail: int = 8, record: bool = False):
    b, _, size, _ = inputs.shape
    h = torch.zeros(b, nca.hidden, size, size, device=inputs.device)
    sp = inputs[:, 2:3]
    logit = torch.zeros(b, device=inputs.device)
    frames = []
    for t in range(steps):
        h = nca(inputs, h)
        if t >= steps - tail:
            logit = logit + (h[:, 0:1] * sp).sum(dim=(1, 2, 3)) / sp.sum(dim=(1, 2, 3)) / tail
        if record:
            frames.append(h[:, 0].detach().cpu())
    return {"logit": logit, "h": h, "frames": frames}


def balanced_bce(logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pos = target > 0.5
    l = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    return 0.5 * (l[pos].mean() + l[~pos].mean())


def wilson(k: float, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - m), min(1.0, c + m))
