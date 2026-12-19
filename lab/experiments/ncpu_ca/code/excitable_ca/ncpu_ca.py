"""Ablation arm 2 of the wave switch: a medium-free neural CA trained the way the NCPU paper trains
(Zhechev & Walas, arXiv 2611.32750), on the switch's own task, layouts, curriculum and held-out episodes.

Taken from NCPU (section III):
  - inputs are discs of radius 4; bit 1 = +1 and bit 0 = -1, so an input at 0 still sends a signal
  - perception: the cell's own value plus 5x5 Sobel x and y, then one hidden layer of 128 units
  - random initialisation (not a zero last layer); stochastic updates, each cell fires with p = 0.5
  - cell values kept in [-1, 1]: bound="clamp" (default; a455, 81f0) is a hard clamp — most cells saturate,
    and 81f0 used that to build a self-sustaining front; bound="tanh" (h <- tanh(h + dh)) is a soft option
  - init_scale scales the last layer's random init (1.0 = PyTorch's default, as in a455 / 81f0)
  - loss: MSE on channel 0 over each output disc, against +0.99 (fire) / -1 (silent), at every frame
  - rollout length drawn uniformly per training step (64-128 here, their adder range); fixed at evaluation
  - an output is "on" when the mean of channel 0 over its disc is positive on the last frame
Needed for the switch's task and not in NCPU: the switch places A, B, P and S at random, so P's and S's
sites are held as two marker channels (NCPU's layout is fixed, so its outputs need no markers). Inputs and
markers are held every tick (NCPU keeps its input channel read-only). No medium or beacons.
setup_steps > 0 adds a setup phase like the switch's: two more channels mark A's and B's sites, and for
setup_steps ticks the CA sees only the four site markers (A's and B's values are 0); then the values turn on
and the run lasts T ticks as before. The loss reads only run frames. setup_steps = 0 (default) is a455 / 81f0.
train_routing_job builds this when medium="ncpu" and trains it with its own loss (model.loss).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .media import ExcitableMediaSimulator

ARCH_NCPU = "ncpu_style_ca_v1"
DISC = 4  # input / output disc radius (NCPU III-B)
N_IN = 4  # A (+1/-1), B (+1/-1), P marker, S marker
TARGET_ON, TARGET_OFF = 0.99, -1.0


def _sobel5():
    d = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    s = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0])
    kx = torch.outer(s, d)
    kx = kx / kx.abs().sum()
    ident = torch.zeros(5, 5)
    ident[2, 2] = 1.0
    return torch.stack([ident, kx, kx.t()])  # (3, 5, 5)


def disc_mask(pos: torch.Tensor, size, radius: int = DISC) -> torch.Tensor:
    """(B, 1, H, W): 1 inside the periodic disc of the given radius around each position."""
    H, W = size
    yy = torch.arange(H, device=pos.device).view(1, H, 1)
    xx = torch.arange(W, device=pos.device).view(1, 1, W)
    dy = (yy - pos[:, 0].view(-1, 1, 1)).abs()
    dx = (xx - pos[:, 1].view(-1, 1, 1)).abs()
    dy, dx = torch.minimum(dy, H - dy), torch.minimum(dx, W - dx)
    return ((dy * dy + dx * dx) <= radius * radius).float().unsqueeze(1)


class NCPUStyleSwitch(nn.Module):
    def __init__(self, *, hidden_dim: int = 16, mlp_dim: int = 128, route_steps: int = 96,
                 t_min: int = 64, t_max: int = 128, fire_rate: float = 0.5, use_checkpoint: bool = True,
                 bound: str = "clamp", init_scale: float = 1.0, setup_steps: int = 0, **ignored):
        super().__init__()
        from .routing import TASK
        self.logic, self.medium = TASK, "ncpu"
        self.hidden_dim, self.mlp_dim = int(hidden_dim), int(mlp_dim)
        self.route_steps, self.warmup_steps = int(route_steps), 0
        self.t_min, self.t_max, self.fire_rate = int(t_min), int(t_max), float(fire_rate)
        if bound not in ("tanh", "clamp"):
            raise ValueError(f"bound must be tanh or clamp, got {bound!r}")
        self.bound, self.init_scale = bound, float(init_scale)
        self.setup_steps = int(setup_steps)
        self.n_in = N_IN + (2 if self.setup_steps > 0 else 0)  # + A and B site markers
        self.event_threshold = 0.0  # an output is on when its disc mean is positive
        self.use_checkpoint = bool(use_checkpoint)
        self.default_g, self.a_init_g = float(ignored.get("default_g", 0.65)), float(ignored.get("a_init_g", 0.4))
        self.media = ExcitableMediaSimulator()  # the training loop sets surrogate options on it; unused
        self.final_sharpness = float(self.media.final_sharpness)
        self.register_buffer("kernels", _sobel5().unsqueeze(1), persistent=False)
        n = 3 * (self.hidden_dim + self.n_in)
        self.fc1 = nn.Conv2d(n, self.mlp_dim, 1)
        self.fc2 = nn.Conv2d(self.mlp_dim, self.hidden_dim, 1)  # random init, as NCPU prefers, scaled down
        with torch.no_grad():
            self.fc2.weight.mul_(self.init_scale)
            self.fc2.bias.mul_(self.init_scale)

    def spec(self) -> Dict[str, object]:
        return {"task": self.logic, "arch": ARCH_NCPU, "medium": "ncpu", "hidden_dim": self.hidden_dim,
                "mlp_dim": self.mlp_dim, "route_steps": self.route_steps, "t_min": self.t_min, "t_max": self.t_max,
                "fire_rate": self.fire_rate, "disc": DISC, "bound": self.bound, "init_scale": self.init_scale,
                "setup_steps": self.setup_steps}

    def set_sharpness(self, value: Optional[float] = None) -> None:
        pass

    def encode(self, bits, positions, port_positions, size, device) -> torch.Tensor:
        from .routing import split_ports
        p, s = split_ports(port_positions, size)
        a_m, b_m = disc_mask(positions[:, 0], size), disc_mask(positions[:, 1], size)
        sign = (2 * bits - 1).view(-1, 2, 1, 1)
        chans = [a_m * sign[:, :1], b_m * sign[:, 1:], disc_mask(p, size), disc_mask(s, size)]
        if self.setup_steps > 0:
            chans += [a_m, b_m]  # A's and B's sites, held through setup and run
        return torch.cat(chans, 1).to(device)

    def update(self, h: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        x = torch.cat([h, inp], 1)
        B, C, H, W = x.shape
        per = F.conv2d(F.pad(x.reshape(B * C, 1, H, W), (2, 2, 2, 2), mode="circular"), self.kernels)
        dh = self.fc2(F.relu(self.fc1(per.view(B, C * 3, H, W))))
        if self.training and self.fire_rate < 1.0:
            dh = dh * (torch.rand(B, 1, H, W, device=h.device) < self.fire_rate).to(dh.dtype)
        if self.bound == "tanh":  # cell values are bipolar in [-1, 1] (NCPU III-B)
            return torch.tanh(h + dh)
        return (h + dh).clamp(-1.0, 1.0)

    def forward(self, bits, positions, *, port_positions=None, grid_size=64, warmup_steps=None,
                route_steps=None, record_fields: bool = False) -> Dict[str, object]:
        from .routing import fixed_sink, fixed_sites, split_ports
        device = next(self.parameters()).device
        bits = bits.to(device=device, dtype=torch.float32)
        positions = positions.to(device=device, dtype=torch.long)
        B = bits.shape[0]
        size = (int(grid_size), int(grid_size)) if isinstance(grid_size, int) else (int(grid_size[0]), int(grid_size[1]))
        if port_positions is None:
            _, _, p_pos = fixed_sites(size)
            port_positions = torch.tensor([[p_pos, fixed_sink(size)]], dtype=torch.long).repeat(B, 1, 1)
        port_positions = port_positions.to(device=device, dtype=torch.long)
        p, s = split_ports(port_positions, size)
        masks = torch.cat([disc_mask(p, size), disc_mask(s, size)], 1)  # (B, 2, H, W)
        if route_steps is not None:
            T = int(route_steps)
        elif self.training:
            T = int(torch.randint(self.t_min, self.t_max + 1, (1,)))
        else:
            T = self.route_steps
        inp = self.encode(bits, positions, port_positions, size, device)
        do_ckpt = self.use_checkpoint and torch.is_grad_enabled() and not record_fields
        h = torch.zeros((B, self.hidden_dim, *size), device=device)
        if self.setup_steps > 0:  # setup: sites only, no input values
            setup_inp = inp.clone()
            setup_inp[:, :2] = 0.0
            for _ in range(self.setup_steps):
                h = checkpoint(self.update, h, setup_inp, use_reentrant=False) if do_ckpt else self.update(h, setup_inp)
        means: List[torch.Tensor] = []
        squares: List[torch.Tensor] = []
        hist: List[torch.Tensor] = []
        for _ in range(T):
            h = checkpoint(self.update, h, inp, use_reentrant=False) if do_ckpt else self.update(h, inp)
            area = masks.sum((-2, -1))
            means.append((h[:, :1] * masks).sum((-2, -1)) / area)  # (B, 2): P's and S's disc means
            squares.append((h[:, :1] ** 2 * masks).sum((-2, -1)) / area)  # and disc means of squares, for the cell MSE
            if record_fields:
                hist.append(h[:, :1].detach())
        trace = torch.stack(means, 1)  # (B, T, 2)
        last = trace[:, -1]
        active = (last > 0).float()
        out = {"logits": 4.0 * last, "smooth_peak": last, "hard_peak": last, "active": active,
               "latency": torch.full_like(active, -1.0), "disc_trace": trace, "disc_sq_trace": torch.stack(squares, 1), "h_final": h, "out_masks": masks,
               "coverage": (h[:, 0] > 0).float().mean((-2, -1)), "port_positions": port_positions,
               "u_trace": torch.stack(hist, 1) if record_fields else None, "final_state": {"h": h}}
        return out

    def loss(self, out: Dict[str, object], targets: torch.Tensor):
        """NCPU's masked MSE: channel 0 inside each output disc, every frame, against +0.99 / -1.
        Returns (loss, plain BCE of the last frame for logging)."""
        mean, sq = out["disc_trace"], out["disc_sq_trace"]  # (B, T, 2)
        t = torch.where(targets.to(mean.device) > 0.5, TARGET_ON, TARGET_OFF).to(mean.dtype).unsqueeze(1)
        mse = (sq - 2 * t * mean + t * t).mean()  # = mean over disc cells and frames of (h0 - t)^2 (equal discs)
        bce = F.binary_cross_entropy_with_logits(out["logits"], targets.to(out["logits"].dtype))
        return mse, bce
