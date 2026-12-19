"""Local CA primitives for Excitable-Media Waveguide Routing.

Components:
  - HiddenCA: fixed Sobel perception plus the cell value, shared 1x1 MLP (no bias),
    residual update with a learned per-channel decay.
  - PropagationFieldGenerator: shared 1x1 heads for directional conductances g (L,R,U,D)
    and activation thresholds theta.
  - OutputDecoder: position-invariant, grid-size-invariant differentiable readout.
  - crop_port: periodic 3x3 crop around a localized port P.

Experimental integrity guarantees:
  - No absolute coordinate inputs or positional embeddings.
  - No position-specific learned parameters.
  - No global pooling inside HiddenCA or any modulation head.
  - Fixed excitable transition rules.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _circular_depthwise(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Apply one fixed 3x3 kernel to every channel on a periodic lattice."""
    channels = x.shape[1]
    weight = kernel.to(dtype=x.dtype, device=x.device).reshape(1, 1, 3, 3).repeat(channels, 1, 1, 1)
    padded = F.pad(x, (1, 1, 1, 1), mode="circular")
    return F.conv2d(padded, weight, groups=channels)


def _sobel_kernels(device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """Standard Sobel pair, scaled by 1/8 as in the neural-CA perception stack."""
    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=device,
        dtype=dtype,
    ) / 8.0
    sobel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=device,
        dtype=dtype,
    ) / 8.0
    return sobel_x, sobel_y


def crop_port(u_trace: torch.Tensor, port_positions: torch.Tensor) -> torch.Tensor:
    """Periodic 3x3 around each port. u_trace is (B, T, C, H, W); ports are (B, 2)."""
    B, T, C, H, W = u_trace.shape
    pos = port_positions.to(device=u_trace.device, dtype=torch.long)
    if pos.dim() == 3:
        pos = pos[:, 0, :]
    dy = torch.tensor([-1, -1, -1, 0, 0, 0, 1, 1, 1], device=pos.device)
    dx = torch.tensor([-1, 0, 1, -1, 0, 1, -1, 0, 1], device=pos.device)
    yy = (pos[:, 0].unsqueeze(1) + dy) % H
    xx = (pos[:, 1].unsqueeze(1) + dx) % W
    flat = u_trace.reshape(B, T, C, H * W)
    index = (yy * W + xx).view(B, 1, 1, 9).expand(B, T, C, 9)
    return flat.gather(-1, index).view(B, T, C, 3, 3)


class HiddenCA(nn.Module):
    """Homogeneous locally interacting Neural Cellular Automaton.

    Receives local observations [h(t), wave u] and applies:
      1. Fixed periodic Sobel-x and Sobel-y, concatenated with the cell's own value.
      2. Shared 1x1 MLP with no bias on any layer.
      3. Residual update with a learned per-channel decay.
    """

    decay_init_alpha = 1e-3

    def __init__(
        self,
        n_in: int,
        hidden_dim: int = 16,
        mlp_dim: int = 64,
        residual_scale: float = 0.25,
        fire_rate: float = 1.0,
        zero_init_output: bool = True,
        use_decay: bool = True,
    ):
        super().__init__()
        self.n_in = int(n_in)
        self.hidden_dim = int(hidden_dim)
        self.mlp_dim = int(mlp_dim)
        self.residual_scale = float(residual_scale)
        self.fire_rate = float(fire_rate)
        self.use_decay = bool(use_decay)

        in_ch = self.hidden_dim + self.n_in
        self.perception = nn.Conv2d(3 * in_ch, self.mlp_dim, kernel_size=1, bias=False)
        self.mlp1 = nn.Conv2d(self.mlp_dim, self.mlp_dim, kernel_size=1, bias=False)
        self.mlp2 = nn.Conv2d(self.mlp_dim, self.hidden_dim, kernel_size=1, bias=False)
        raw0 = float(torch.log(torch.expm1(torch.tensor(self.decay_init_alpha))))
        self.decay_raw = nn.Parameter(torch.full((1, self.hidden_dim, 1, 1), raw0))
        if not self.use_decay:
            # Ablation: decay was unused for accuracy; freeze α≈0 so h is pure residual.
            with torch.no_grad():
                self.decay_raw.fill_(-20.0)
            self.decay_raw.requires_grad_(False)

        with torch.no_grad():
            nn.init.kaiming_normal_(self.perception.weight, nonlinearity="relu")
            nn.init.kaiming_normal_(self.mlp1.weight, nonlinearity="relu")
            # Run CA: zero output → identity residual at init. Config CA: small Kaiming so
            # warmup beacons immediately imprint h_cfg (otherwise warmup is a no-op).
            if zero_init_output:
                nn.init.zeros_(self.mlp2.weight)
            else:
                nn.init.kaiming_normal_(self.mlp2.weight, nonlinearity="tanh")
                self.mlp2.weight.mul_(0.1)

    def channel_decay(self) -> torch.Tensor:
        """Per-channel alpha, shape (1, hidden_dim, 1, 1), in (0, 1)."""
        if not self.use_decay:
            return self.decay_raw.new_zeros((1, self.hidden_dim, 1, 1))
        return F.softplus(self.decay_raw).clamp(max=1.0 - 1e-4)

    def forward(
        self,
        h: torch.Tensor,
        u_in: torch.Tensor,
        stochastic_mask: bool = False,
    ) -> torch.Tensor:
        """One synchronous local update: h <- (1 - alpha) h + mask * delta."""
        x = torch.cat([h, u_in], dim=1)
        sobel_x, sobel_y = _sobel_kernels(x.device, x.dtype)
        perceived = torch.cat(
            [x, _circular_depthwise(x, sobel_x), _circular_depthwise(x, sobel_y)],
            dim=1,
        )
        feat = F.silu(self.perception(perceived))
        feat = F.silu(self.mlp1(feat))
        delta = self.residual_scale * torch.tanh(self.mlp2(feat))
        retained = h if not self.use_decay else (1.0 - self.channel_decay()) * h
        if stochastic_mask and self.fire_rate < 1.0:
            B, _, H, W = h.shape
            mask = (torch.rand((B, 1, H, W), device=h.device) < self.fire_rate).to(h.dtype)
            return retained + mask * delta
        return retained + delta


class PropagationFieldGenerator(nn.Module):
    """Generates local directional conductances g(L,R,U,D) and thresholds theta from h.

    The box is the set of controls for which a uniform field stays dark and a
    single pulse remains a ring that dies. On a 64x64 lattice, g=0.78 at
    theta=0.35 still dies; g=0.82 fills the grid and stays lit.
    """

    def __init__(
        self,
        hidden_dim: int,
        n_in: int,
        *,
        learn_directional: bool = True,
        learn_threshold: bool = True,
        learn_refractory: bool = False,
        default_g: float = 0.65,
        g_max: float = 0.78,
        default_theta: float = 0.50,
        theta_min: float = 0.35,
        theta_max: float = 0.90,
        default_r_decay: float = 0.72,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_in = int(n_in)
        self.learn_directional = bool(learn_directional)
        self.learn_threshold = bool(learn_threshold)
        self.learn_refractory = bool(learn_refractory)
        self.default_g = float(default_g)
        self.g_max = float(g_max)
        self.default_theta = float(default_theta)
        self.theta_min = float(theta_min)
        self.theta_max = float(theta_max)
        self.default_r_decay = float(default_r_decay)
        if not (0.0 < self.default_g <= self.g_max <= 1.0):
            raise ValueError(f"conductance box must satisfy 0 < default_g <= g_max <= 1, got {self.default_g}, {self.g_max}")
        if not (0.0 < self.theta_min <= self.default_theta <= self.theta_max):
            raise ValueError(
                f"threshold box must satisfy 0 < theta_min <= default <= theta_max, "
                f"got {self.theta_min}, {self.default_theta}, {self.theta_max}"
            )

        if self.learn_directional:
            self.g_head = nn.Conv2d(self.hidden_dim, self.n_in * 4, kernel_size=1)
            with torch.no_grad():
                self.g_head.weight.normal_(0.0, 0.02)
                p = min(max(self.default_g / self.g_max, 1e-3), 1.0 - 1e-3)
                self.g_head.bias.fill_(float(torch.logit(torch.tensor(p))))
        else:
            self.g_head = None

        if self.learn_threshold:
            self.theta_head = nn.Conv2d(self.hidden_dim, self.n_in, kernel_size=1)
            with torch.no_grad():
                self.theta_head.weight.normal_(0.0, 0.02)
                frac = (self.default_theta - self.theta_min) / max(1e-6, self.theta_max - self.theta_min)
                frac = min(max(frac, 1e-3), 1.0 - 1e-3)
                self.theta_head.bias.fill_(float(torch.logit(torch.tensor(frac))))
        else:
            self.theta_head = None

        if self.learn_refractory:
            self.r_head = nn.Conv2d(self.hidden_dim, self.n_in, kernel_size=1)
            with torch.no_grad():
                self.r_head.weight.normal_(0.0, 0.02)
                frac = (self.default_r_decay - 0.40) / 0.50
                frac = min(max(frac, 1e-3), 1.0 - 1e-3)
                self.r_head.bias.fill_(float(torch.logit(torch.tensor(frac))))
        else:
            self.r_head = None

    def forward(
        self, h: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B, _, H, W = h.shape
        if self.g_head is not None:
            g = (self.g_max * torch.sigmoid(self.g_head(h))).view(B, self.n_in, 4, H, W)
        else:
            g = h.new_full((B, self.n_in, 4, H, W), self.default_g)

        if self.theta_head is not None:
            theta = self.theta_min + (self.theta_max - self.theta_min) * torch.sigmoid(self.theta_head(h))
        else:
            theta = h.new_full((B, self.n_in, H, W), self.default_theta)

        if self.r_head is not None:
            r_decay = 0.40 + 0.50 * torch.sigmoid(self.r_head(h))
        else:
            r_decay = None

        return g, theta, r_decay


class OutputDecoder(nn.Module):
    """Position-invariant, grid-size-invariant differentiable readout."""

    def __init__(
        self,
        eval_start_frac: float = 0.0,
        event_threshold: float = 0.5,
        spatial_beta: float = 16.0,
        temporal_beta: float = 12.0,
        logit_scale: float = 8.0,
    ):
        super().__init__()
        self.eval_start_frac = float(eval_start_frac)
        self.event_threshold = float(event_threshold)
        self.spatial_beta = float(spatial_beta)
        self.temporal_beta = float(temporal_beta)
        self.logit_scale = float(logit_scale)

    @staticmethod
    def _boltzmann_max(x: torch.Tensor, dim: int, beta: float) -> torch.Tensor:
        w = torch.softmax(beta * x, dim=dim)
        return (w * x).sum(dim=dim)

    def decode(
        self,
        u_out_trace: torch.Tensor,
        eval_start: Optional[int] = None,
        eval_end: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decode trace (B, T, n_out, H, W) into per-channel scores & events."""
        B, T, n_out, H, W = u_out_trace.shape
        t0 = min(T - 1, int(round(self.eval_start_frac * T))) if eval_start is None else max(0, min(T - 1, int(eval_start)))
        t1 = T if eval_end is None else max(t0 + 1, min(T, int(eval_end)))
        window = u_out_trace[:, t0:t1]

        flat_spatial = window.reshape(B, window.shape[1], n_out, H * W)
        spatial_smooth = self._boltzmann_max(flat_spatial, dim=-1, beta=self.spatial_beta)
        smooth_peak = self._boltzmann_max(spatial_smooth, dim=1, beta=self.temporal_beta)
        logits = self.logit_scale * (smooth_peak - self.event_threshold)

        with torch.no_grad():
            full_spatial_max = u_out_trace.amax(dim=(-2, -1))
            hard_peak = window.amax(dim=(1, 3, 4))
            active = (hard_peak >= self.event_threshold).to(torch.float32)

            crossed = full_spatial_max >= self.event_threshold
            any_crossed = crossed.any(dim=1)
            first_tick = crossed.to(torch.float32).argmax(dim=1)
            latency = torch.where(any_crossed, first_tick, torch.full_like(first_tick, -1))

        return {
            "logits": logits,
            "smooth_peak": smooth_peak,
            "hard_peak": hard_peak,
            "active": active,
            "latency": latency,
            "spatial_max_trace": full_spatial_max,
        }
