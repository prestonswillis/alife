"""Modular Learned CA with Excitable-Media Interfaces (V1.0).

Components:
  - HiddenCA: fixed Sobel perception plus the cell value, shared 1x1 MLP, residual update
    with a learned per-channel decay.
  - PropagationFieldGenerator: shared 1x1 heads for directional conductances g (L,R,U,D)
    and activation thresholds theta (plus optional refractory control ablation).
  - OutputExcitationGenerator: shared 1x1 head producing local drive e_C = sigmoid(W_C h + b_C).
  - OutputDecoder: position-invariant, grid-size-invariant channel-wide readout.
  - LearnedCAExcitableSystem: coupled simulation with batched BPTT rollout.

Experimental integrity guarantees:
  - No absolute coordinate inputs or positional embeddings.
  - No position-specific learned parameters.
  - No global pooling inside HiddenCA or any modulation head.
  - No direct communication between input media.
  - Fixed excitable transition rules.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .media import ExcitableMediaSimulator, InputEncoder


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


def _local_deviation(x: torch.Tensor) -> torch.Tensor:
    """Center minus the 3x3 mean. Zero on a flat field, positive on a local bump."""
    kernel = x.new_full((3, 3), 1.0 / 9.0)
    return x - _circular_depthwise(x, kernel)


def port_mark(
    positions: torch.Tensor,
    grid_size: int | Tuple[int, int],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Static 1 on the port cell. Shape (B, 1, H, W). This tensor never enters the excitable update."""
    if isinstance(grid_size, int):
        H = W = int(grid_size)
    else:
        H, W = int(grid_size[0]), int(grid_size[1])
    pos = positions.to(device=device, dtype=torch.long)
    if pos.dim() == 3:
        pos = pos[:, 0, :]
    B = int(pos.shape[0])
    mark = torch.zeros((B, 1, H, W), device=device, dtype=dtype)
    mark[torch.arange(B, device=device), 0, pos[:, 0] % H, pos[:, 1] % W] = 1.0
    return mark


def standing_inputs(
    bits: torch.Tensor,
    positions: torch.Tensor,
    grid_size: int | Tuple[int, int],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """One cell per input bit, held at 1 for the whole episode when that bit is on.

    Shape (B, n_in, H, W). A zero bit writes an empty channel. This tensor is not
    stepped by the excitable medium.
    """
    bits = bits.to(device=device, dtype=dtype)
    pos = positions.to(device=device, dtype=torch.long)
    channels = []
    for c in range(int(bits.shape[1])):
        mark = port_mark(pos[:, c, :], grid_size, device=device, dtype=dtype)
        channels.append(mark * bits[:, c].view(-1, 1, 1, 1))
    return torch.cat(channels, dim=1)


def crop_port(u_out_trace: torch.Tensor, port_positions: torch.Tensor) -> torch.Tensor:
    """Periodic 3x3 of Y around each port. u_out_trace is (B, T, C, H, W); ports are (B, 2)."""
    B, T, C, H, W = u_out_trace.shape
    pos = port_positions.to(device=u_out_trace.device, dtype=torch.long)
    if pos.dim() == 3:
        pos = pos[:, 0, :]
    dy = torch.tensor([-1, -1, -1, 0, 0, 0, 1, 1, 1], device=pos.device)
    dx = torch.tensor([-1, 0, 1, -1, 0, 1, -1, 0, 1], device=pos.device)
    yy = (pos[:, 0].unsqueeze(1) + dy) % H
    xx = (pos[:, 1].unsqueeze(1) + dx) % W
    flat = u_out_trace.reshape(B, T, C, H * W)
    index = (yy * W + xx).view(B, 1, 1, 9).expand(B, T, C, 9)
    return flat.gather(-1, index).view(B, T, C, 3, 3)


class HiddenCA(nn.Module):
    """Homogeneous locally interacting Neural Cellular Automaton.

    Receives local observations [h(t), input wave u] and applies:
      1. Fixed periodic Sobel-x and Sobel-y, concatenated with the cell's own value.
      2. Shared 1x1 MLP with no bias on any layer.
      3. Residual update with a learned per-channel decay and an optional stochastic mask.

    The three MLP layers have no bias and the last layer's weight starts at zero,
    so an all-zero neighborhood writes exactly zero for any weights. Each hidden
    channel has one decay scalar, shared by every cell:

      alpha_c = clamp(softplus(phi_c), max=1-1e-4)
      h_c <- (1 - alpha_c) * h_c + mask * residual_scale * tanh(MLP(...))_c

    phi_c is initialized so alpha_c = 0.001. Over 64 ticks a stored value keeps
    about 94% of its magnitude, and a blank grid stays blank.
    """

    decay_init_alpha = 1e-3

    def __init__(
        self,
        n_in: int,
        hidden_dim: int = 16,
        mlp_dim: int = 64,
        residual_scale: float = 0.25,
        fire_rate: float = 1.0,
    ):
        super().__init__()
        self.n_in = int(n_in)
        self.hidden_dim = int(hidden_dim)
        self.mlp_dim = int(mlp_dim)
        self.residual_scale = float(residual_scale)
        self.fire_rate = float(fire_rate)

        # h plus one wave channel per input bit. P is not an input.
        in_ch = self.hidden_dim + self.n_in
        # Identity + Sobel-x + Sobel-y, one block per input channel.
        self.perception = nn.Conv2d(3 * in_ch, self.mlp_dim, kernel_size=1, bias=False)
        self.mlp1 = nn.Conv2d(self.mlp_dim, self.mlp_dim, kernel_size=1, bias=False)
        self.mlp2 = nn.Conv2d(self.mlp_dim, self.hidden_dim, kernel_size=1, bias=False)
        # Inverse softplus of decay_init_alpha, one scalar per channel.
        raw0 = float(torch.log(torch.expm1(torch.tensor(self.decay_init_alpha))))
        self.decay_raw = nn.Parameter(torch.full((1, self.hidden_dim, 1, 1), raw0))

        with torch.no_grad():
            nn.init.kaiming_normal_(self.perception.weight, nonlinearity="relu")
            nn.init.kaiming_normal_(self.mlp1.weight, nonlinearity="relu")
            nn.init.zeros_(self.mlp2.weight)

    def channel_decay(self) -> torch.Tensor:
        """Per-channel alpha, shape (1, hidden_dim, 1, 1), in (0, 1)."""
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
        retained = (1.0 - self.channel_decay()) * h
        if stochastic_mask and self.fire_rate < 1.0:
            B, _, H, W = h.shape
            mask = (torch.rand((B, 1, H, W), device=h.device) < self.fire_rate).to(h.dtype)
            return retained + mask * delta
        return retained + delta


class PropagationFieldGenerator(nn.Module):
    """Generates local input-medium modulation fields from hidden CA state h.

    Outputs:
      - g: (B, n_in, 4, H, W) directional conductances in (0, g_max].
      - theta: (B, n_in, H, W) local activation thresholds in [theta_min, theta_max].
      - r_decay: optional (B, n_in, H, W) refractory decay (only when learn_refractory=True).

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


class OutputExcitationGenerator(nn.Module):
    """Local excitation drive from the hidden state h.

    e_C = sigmoid(W_C · h + b_C). A zero hidden state produces only the resting
    bias; a steady latched h can hold e_C high after the input wave passes.
    """

    def __init__(self, hidden_dim: int, n_out: int, init_bias: float = -3.0):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_out = int(n_out)
        self.head = nn.Conv2d(self.hidden_dim, self.n_out, kernel_size=1)
        with torch.no_grad():
            self.head.weight.normal_(0.0, 1.0)
            self.head.bias.fill_(float(init_bias))
        # A free bias paints the same value on every cell and soaks up the XOR loss.
        self.head.bias.requires_grad_(False)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(h)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(h))


class OutputDecoder(nn.Module):
    """Position-invariant, grid-size-invariant channel-wide output decoder.

    Aggregates output-channel activity over space and a temporal evaluation
    window without feeding any information back into the hidden CA.

    Uses Boltzmann softmax-weighted smooth maximum so that:
      1. Gradients flow smoothly to active cells.
      2. Scores stay bounded in [0, 1] regardless of grid size (32..128+).
      3. Repeated excitation events in the window collapse to a single logical 1.
    """

    def __init__(
        self,
        eval_start_frac: float = 0.25,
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
        """Decode output trace (B, T, n_out, H, W) into per-channel scores & events."""
        B, T, n_out, H, W = u_out_trace.shape
        t0 = min(T - 1, int(round(self.eval_start_frac * T))) if eval_start is None else max(0, min(T - 1, int(eval_start)))
        t1 = T if eval_end is None else max(t0 + 1, min(T, int(eval_end)))
        window = u_out_trace[:, t0:t1]  # (B, Tw, n_out, H, W)

        flat_spatial = window.reshape(B, window.shape[1], n_out, H * W)
        spatial_smooth = self._boltzmann_max(flat_spatial, dim=-1, beta=self.spatial_beta)  # (B, Tw, n_out)
        smooth_peak = self._boltzmann_max(spatial_smooth, dim=1, beta=self.temporal_beta)   # (B, n_out)
        logits = self.logit_scale * (smooth_peak - self.event_threshold)

        with torch.no_grad():
            full_spatial_max = u_out_trace.amax(dim=(-2, -1))  # (B, T, n_out)
            hard_peak = window.amax(dim=(1, 3, 4))             # (B, n_out)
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


class LearnedCAExcitableSystem(nn.Module):
    """Full V1.0 Learned Cellular Automaton with Excitable-Media Interfaces.

    Works on any 2D grid size (H, W) without changing learned parameters.
    """

    def __init__(
        self,
        input_names: Sequence[str] = ("A", "B"),
        output_names: Sequence[str] = ("Y",),
        *,
        hidden_dim: int = 16,
        mlp_dim: int = 64,
        unroll_steps: int = 64,
        pulse_radius: int = 1,
        fire_rate: float = 1.0,
        init_h_noise: float = 0.0,
        g_max: float = 0.78,
        theta_min: float = 0.35,
        theta_max: float = 0.90,
        default_g: float = 0.65,
        default_theta: float = 0.50,
        learn_directional: bool = True,
        learn_threshold: bool = True,
        learn_refractory: bool = False,
        direct_output: bool = True,
        wave_g: float = 0.65,
        wave_theta: float = 0.50,
        eval_start_frac: float = 0.97,
        event_threshold: float = 0.5,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        self.input_names = tuple(str(n) for n in input_names)
        self.output_names = tuple(str(n) for n in output_names)
        self.n_in = len(self.input_names)
        self.n_out = len(self.output_names)
        self.hidden_dim = int(hidden_dim)
        self.mlp_dim = int(mlp_dim)
        self.unroll_steps = int(unroll_steps)
        self.pulse_radius = int(pulse_radius)
        self.fire_rate = float(fire_rate)
        self.init_h_noise = float(init_h_noise)
        self.g_max = float(g_max)
        self.theta_min = float(theta_min)
        self.theta_max = float(theta_max)
        self.default_g = float(default_g)
        self.default_theta = float(default_theta)
        self.learn_directional = bool(learn_directional)
        self.learn_threshold = bool(learn_threshold)
        self.learn_refractory = bool(learn_refractory)
        self.direct_output = bool(direct_output)
        self.wave_g = float(wave_g)
        self.wave_theta = float(wave_theta)
        self.eval_start_frac = float(eval_start_frac)
        self.event_threshold = float(event_threshold)
        self.use_checkpoint = bool(use_checkpoint)

        self.media = ExcitableMediaSimulator()
        self.hidden_ca = HiddenCA(
            n_in=self.n_in,
            hidden_dim=self.hidden_dim,
            mlp_dim=self.mlp_dim,
            fire_rate=self.fire_rate,
        )
        self.out_gen = OutputExcitationGenerator(
            hidden_dim=self.hidden_dim,
            n_out=self.n_out,
        )
        self.decoder = OutputDecoder(
            eval_start_frac=self.eval_start_frac,
            event_threshold=self.event_threshold,
        )
        self._weights_loaded = False

    def spec(self) -> Dict[str, object]:
        return {
            "input_names": list(self.input_names),
            "output_names": list(self.output_names),
            "hidden_dim": self.hidden_dim,
            "mlp_dim": self.mlp_dim,
            "unroll_steps": self.unroll_steps,
            "pulse_radius": self.pulse_radius,
            "fire_rate": self.fire_rate,
            "decay": "per_channel_softplus",
            "decay_init_alpha": self.hidden_ca.decay_init_alpha,
            "init_h_noise": self.init_h_noise,
            "g_max": self.g_max,
            "theta_min": self.theta_min,
            "theta_max": self.theta_max,
            "default_g": self.default_g,
            "default_theta": self.default_theta,
            "learn_directional": self.learn_directional,
            "learn_threshold": self.learn_threshold,
            "learn_refractory": self.learn_refractory,
            "direct_output": self.direct_output,
            "wave_g": self.wave_g,
            "wave_theta": self.wave_theta,
            "eval_start_frac": self.eval_start_frac,
            "event_threshold": self.event_threshold,
            "port_mark": False,
            "standing_inputs": False,
            "input_wave": True,
        }

    def init_state(
        self,
        batch_size: int,
        grid_size: int | Tuple[int, int],
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        h_noise_std: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Reset all dynamic states to rest (optional small random init for h)."""
        if isinstance(grid_size, int):
            H, W = grid_size, grid_size
        else:
            H, W = int(grid_size[0]), int(grid_size[1])
        if device is None:
            device = next(self.parameters()).device
        u_in = torch.zeros((batch_size, self.n_in, H, W), device=device, dtype=dtype)
        r_in = torch.zeros((batch_size, self.n_in, H, W), device=device, dtype=dtype)
        u_out = torch.zeros((batch_size, self.n_out, H, W), device=device, dtype=dtype)
        r_out = torch.zeros((batch_size, self.n_out, H, W), device=device, dtype=dtype)
        noise = self.init_h_noise if h_noise_std is None else float(h_noise_std)
        if noise > 0.0:
            h = torch.randn((batch_size, self.hidden_dim, H, W), device=device, dtype=dtype) * noise
        else:
            h = torch.zeros((batch_size, self.hidden_dim, H, W), device=device, dtype=dtype)
        return {
            "u_in": u_in,
            "r_in": r_in,
            "h": h,
            "u_out": u_out,
            "r_out": r_out,
        }

    def step_tensors(
        self,
        h: torch.Tensor,
        u_out: torch.Tensor,
        r_out: torch.Tensor,
        u_in: torch.Tensor,
        r_in: torch.Tensor,
        pulse: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One synchronous step. Fixed g and theta carry the input wave; h reads it."""
        B, _, H, W = u_in.shape
        g = u_in.new_full((B, self.n_in, 4, H, W), self.wave_g)
        theta = u_in.new_full((B, self.n_in, H, W), self.wave_theta)
        u_next, r_next = self.media.step_input(u_in, r_in, g, theta, pulse=pulse)
        h_next = self.hidden_ca(
            h, u_next, stochastic_mask=(self.training and self.fire_rate < 1.0)
        )
        e_out = self.out_gen(h_next)
        if self.direct_output:
            u_out_next = e_out
            r_out_next = r_out
        else:
            u_out_next, r_out_next = self.media.step_output(u_out, r_out, e_out)
        return h_next, u_out_next, r_out_next, u_next, r_next, e_out

    def step_state(
        self,
        state: Dict[str, torch.Tensor],
        pulse: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Step a state dict and return (next_state, diagnostics_fields)."""
        h, u_out, r_out, u_in, r_in, e_out = self.step_tensors(
            state["h"],
            state["u_out"],
            state["r_out"],
            state["u_in"],
            state["r_in"],
            pulse=pulse,
        )
        next_state = {
            "u_in": u_in,
            "r_in": r_in,
            "h": h,
            "u_out": u_out,
            "r_out": r_out,
        }
        return next_state, {"e_out": e_out}

    def _ckpt_step(
        self,
        h: torch.Tensor,
        u_out: torch.Tensor,
        r_out: torch.Tensor,
        u_in: torch.Tensor,
        r_in: torch.Tensor,
        pulse: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_n, u_out_n, r_out_n, u_n, r_n, _ = self.step_tensors(
            h, u_out, r_out, u_in, r_in, pulse=pulse
        )
        return h_n, u_out_n, r_out_n, u_n, r_n

    def forward(
        self,
        bits: torch.Tensor,
        positions: torch.Tensor,
        *,
        port_positions: Optional[torch.Tensor] = None,
        grid_size: int | Tuple[int, int] = 64,
        steps: Optional[int] = None,
        record_fields: bool = False,
    ) -> Dict[str, object]:
        """Run a full batched episode and decode Y in the 3x3 around P.

        A and B are one-tick pulses into the input wave. P is only the cell
        the decoder reads. g and theta are fixed scalars, equal on every neighbor.

        Args:
            bits: (B, n_in) logical input values in {0, 1}.
            positions: (B, n_in, 2) spatial (y, x) injection coordinates.
            port_positions: (B, 2) cell where Y is read. Sampled uniformly when omitted.
            grid_size: lattice size H or (H, W).
            steps: rollout length T (defaults to self.unroll_steps).
            record_fields: if True, records intermediate (h, e_out) for analysis.
        """
        device = next(self.parameters()).device
        bits = bits.to(device=device, dtype=torch.float32)
        positions = positions.to(device=device, dtype=torch.long)
        B = bits.shape[0]
        T = self.unroll_steps if steps is None else int(steps)
        if port_positions is None:
            port_positions = InputEncoder.sample_positions(B, 1, grid_size)[:, 0, :]
        port_positions = port_positions.to(device=device, dtype=torch.long)
        if port_positions.dim() == 3:
            port_positions = port_positions[:, 0, :]

        pulse0 = InputEncoder(self.pulse_radius).encode_batch(bits, positions, grid_size).to(device)
        state = self.init_state(B, grid_size, device=device)
        h, u_out, r_out = state["h"], state["u_out"], state["r_out"]
        u_in, r_in = state["u_in"], state["r_in"]
        no_pulse = torch.zeros_like(pulse0)

        u_out_steps: List[torch.Tensor] = []
        z_out_steps: List[torch.Tensor] = []
        t0 = min(T - 1, int(round(self.eval_start_frac * T)))
        history: Optional[Dict[str, List[torch.Tensor]]] = (
            {"h": [], "e_out": []} if record_fields else None
        )

        do_ckpt = self.use_checkpoint and torch.is_grad_enabled() and not record_fields
        for t in range(T):
            pulse = pulse0 if t == 0 else no_pulse
            if do_ckpt:
                h, u_out, r_out, u_in, r_in = checkpoint(
                    self._ckpt_step,
                    h,
                    u_out,
                    r_out,
                    u_in,
                    r_in,
                    pulse,
                    use_reentrant=False,
                )
            else:
                h, u_out, r_out, u_in, r_in, e_out = self.step_tensors(
                    h, u_out, r_out, u_in, r_in, pulse=pulse
                )
                if history is not None:
                    history["h"].append(h.detach())
                    history["e_out"].append(e_out.detach())
            u_out_steps.append(u_out)
            if self.direct_output and t >= t0:
                z_out_steps.append(self.out_gen.logits(h))

        u_out_trace = torch.stack(u_out_steps, dim=1)  # (B, T, n_out, H, W)
        decoded = self.decoder.decode(u_out_trace)
        if self.direct_output and z_out_steps:
            # Score every cell on the grid over ticks t0..T-1 using pre-sigmoid logits.
            z_window = torch.stack(z_out_steps, dim=1)  # (B, Tw, n_out, H, W)
            decoded["z_window"] = z_window
            decoded["logits"] = z_window.mean(dim=(1, 3, 4))
            decoded["active"] = (
                u_out_trace[:, t0:].mean(dim=(1, 3, 4)) >= self.event_threshold
            ).to(torch.float32)
        result: Dict[str, object] = {
            **decoded,
            "u_out_trace": u_out_trace,
            "port_positions": port_positions,
            "final_state": {
                "u_in": u_in,
                "r_in": r_in,
                "h": h,
                "u_out": u_out,
                "r_out": r_out,
            },
        }
        if history is not None:
            result["history"] = {k: torch.stack(v, dim=1) for k, v in history.items()}
        return result
