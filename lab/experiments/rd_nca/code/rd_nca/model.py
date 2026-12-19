"""A neural cellular automaton (NCA) that steers a self-organizing Gray-Scott reaction-diffusion medium.

The medium forms spots on its own (Gray-Scott, "mitosis" regime). Each cell of the NCA sees the medium
(u, v), a beacon channel and its own hidden state, and outputs a small local change to the medium's feed
rate F and kill rate k. Task: keep spots inside a disc around the beacon and clear them everywhere else.
The NCA is told only where the beacon is, not the disc: it has to spread that through its hidden state.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Karl Sims's 9-point Laplacian (unit grid spacing), Du = 1.0, Dv = 0.5, dt = 1.
_LAP = torch.tensor([[0.05, 0.2, 0.05], [0.2, -1.0, 0.2], [0.05, 0.2, 0.05]])
F0, K0 = 0.0367, 0.0649  # spots that settle into a steady lattice (~20% of cells with v > 0.2)
SPOT = 0.2  # a cell is "in a spot" when v > SPOT


def _pad(x: torch.Tensor) -> torch.Tensor:
    return F.pad(x, (1, 1, 1, 1), mode="circular")


class GrayScott(nn.Module):
    def __init__(self, du: float = 1.0, dv: float = 0.5, f0: float = F0, k0: float = K0):
        super().__init__()
        self.register_buffer("lap", _LAP.view(1, 1, 3, 3).clone())
        self.du, self.dv, self.f0, self.k0 = du, dv, f0, k0

    def laplacian(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        return F.conv2d(_pad(x.reshape(b * c, 1, h, w)), self.lap).view(b, c, h, w)

    def step(self, u, v, df=None, dk=None):
        f = self.f0 + (df if df is not None else 0.0)
        k = self.k0 + (dk if dk is not None else 0.0)
        uvv = u * v * v
        u2 = u + self.du * self.laplacian(u) - uvv + f * (1.0 - u)
        v2 = v + self.dv * self.laplacian(v) + uvv - (f + k) * v
        return u2.clamp(0.0, 1.0), v2.clamp(0.0, 1.0)

    @torch.no_grad()
    def self_organize(self, n: int, size: int, steps: int = 2000, seed: int = 0, device=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """n spot patterns grown from random seeds by the medium alone (no NCA)."""
        g = torch.Generator().manual_seed(seed)
        u = torch.ones(n, 1, size, size)
        v = torch.zeros(n, 1, size, size)
        for b in range(n):
            for _ in range(12):
                x, y = torch.randint(0, size - 4, (2,), generator=g).tolist()
                u[b, 0, x:x + 4, y:y + 4] = 0.5
                v[b, 0, x:x + 4, y:y + 4] = 0.5
        u, v = u.to(device), v.to(device)
        for _ in range(steps):
            u, v = self.step(u, v)
        return u, v


class NCA(nn.Module):
    """Mordvintsev-style NCA: fixed perception (identity, Sobel x/y, Laplacian), per-cell MLP,
    residual update of the hidden channels, plus two bounded controls (dF, dk) on the medium."""

    def __init__(self, hidden: int = 12, mlp: int = 64, max_df: float = 0.02, max_dk: float = 0.02,
                 h_clip: float = None):
        super().__init__()
        self.hidden = hidden
        self.h_clip = h_clip  # bound on the hidden state (None: unbounded, as run 268d trained)
        self.n_in = 3 + hidden  # u, v, beacon, hidden
        self.max_df, self.max_dk = max_df, max_dk
        sx = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
        kernels = torch.stack([torch.tensor([[0.0, 0, 0], [0, 1, 0], [0, 0, 0]]), sx, sx.t(), _LAP])
        self.register_buffer("kernels", kernels.unsqueeze(1))  # (4, 1, 3, 3)
        self.fc1 = nn.Conv2d(self.n_in * 4, mlp, 1)
        self.fc2 = nn.Conv2d(mlp, hidden + 2, 1)
        with torch.no_grad():  # start as a do-nothing controller (the medium runs as it would alone)
            self.fc2.weight.zero_()
            self.fc2.bias.zero_()

    def perceive(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        y = F.conv2d(_pad(x.reshape(b * c, 1, h, w)), self.kernels)  # (b*c, 4, h, w)
        return y.view(b, c * 4, h, w)

    def forward(self, u, v, beacon, h):
        x = torch.cat([u, v, beacon, h], dim=1)
        out = self.fc2(F.relu(self.fc1(self.perceive(x))))
        h = h + out[:, : self.hidden]
        if self.h_clip is not None:
            h = h.clamp(-self.h_clip, self.h_clip)
        df = self.max_df * torch.tanh(out[:, self.hidden: self.hidden + 1])
        dk = self.max_dk * torch.tanh(out[:, self.hidden + 1:])
        return h, df, dk


def disc_mask(centers: torch.Tensor, size: int, radius: float) -> torch.Tensor:
    """(B, 1, H, W) 1 inside the (periodic) disc of each center."""
    ys = torch.arange(size, device=centers.device).view(1, size, 1).float()
    xs = torch.arange(size, device=centers.device).view(1, 1, size).float()
    cy, cx = centers[:, 0].view(-1, 1, 1).float(), centers[:, 1].view(-1, 1, 1).float()
    dy = torch.remainder(ys - cy + size / 2, size) - size / 2
    dx = torch.remainder(xs - cx + size / 2, size) - size / 2
    return ((dy * dy + dx * dx) <= radius * radius).float().unsqueeze(1)


def beacon_map(centers: torch.Tensor, size: int) -> torch.Tensor:
    return disc_mask(centers, size, 1.5)


def rollout(nca, medium, u, v, centers, steps: int, record: bool = False) -> Dict[str, torch.Tensor]:
    """Run NCA + medium together; returns v averaged over the last quarter (and frames if record)."""
    size = u.shape[-1]
    beacon = beacon_map(centers, size)
    h = torch.zeros(u.shape[0], nca.hidden, size, size, device=u.device) if nca is not None else None
    tail = max(1, steps // 4)
    v_avg = torch.zeros_like(v)
    frames = []
    ctrl = torch.zeros((), device=u.device)
    for t in range(steps):
        if nca is not None:
            h, df, dk = nca(u, v, beacon, h)
            ctrl = ctrl + (df.pow(2).mean() + dk.pow(2).mean())
        else:
            df = dk = None
        u, v = medium.step(u, v, df, dk)
        if t >= steps - tail:
            v_avg = v_avg + v / tail
        if record and t % 4 == 0:
            frames.append(v.detach().cpu())
    return {"u": u, "v": v, "v_avg": v_avg, "ctrl": ctrl / steps, "frames": frames}


def score(v: torch.Tensor, mask: torch.Tensor, base_density: float) -> Dict[str, torch.Tensor]:
    """Per episode: spot density inside the disc (relative to the medium's own) and spot cover outside.
    Success = inside keeps >= half its spots and outside has <= 1% of its cells in spots."""
    spot = (v > SPOT).float()
    inside = (spot * mask).sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3)).clamp(min=1)
    outside = (spot * (1 - mask)).sum(dim=(1, 2, 3)) / (1 - mask).sum(dim=(1, 2, 3)).clamp(min=1)
    rel = inside / base_density
    return {"inside": rel, "outside": outside, "success": ((rel >= 0.5) & (outside <= 0.01)).float()}


def smooth(x: torch.Tensor, k: int = 7) -> torch.Tensor:
    p = k // 2
    return F.avg_pool2d(F.pad(x, (p, p, p, p), mode="circular"), k, stride=1)


def loss_fn(v_avg: torch.Tensor, mask: torch.Tensor, base_v: float, balanced: bool = False) -> torch.Tensor:
    """Smoothed v should match the medium's own spot density inside the disc and be 0 outside.
    balanced: the inside and the outside count equally (the disc is ~15% of the grid)."""
    target = smooth(mask) * base_v
    err = (smooth(v_avg) - target).pow(2) / (base_v ** 2)
    if not balanced:
        return err.mean()
    inside = (err * mask).sum() / mask.sum().clamp(min=1)
    outside = (err * (1 - mask)).sum() / (1 - mask).sum().clamp(min=1)
    return 0.5 * (inside + outside)


def wilson(k: float, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - m), min(1.0, c + m))
