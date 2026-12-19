"""Fixed-rule soft resistive medium and spatial input encoder.

All spatial boundaries are periodic (2D torus). Every physics constant is a
non-trainable buffer.

Bulk cells carry a continuous potential (no all-or-none spike). Binary decisions
happen only at readout ports via OutputDecoder.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class InputEncoder:
    """Injects localized excitation pulses at arbitrary periodic 2D locations.

    Encoding:
      - Logical 0 -> no excitation pulse (all zeros).
      - Logical 1 -> localized pulse centered at (y, x) wrapped periodically.
    """

    def __init__(self, pulse_radius: int = 1, pulse_amplitude: float = 1.0):
        self.pulse_radius = int(pulse_radius)
        self.pulse_amplitude = float(pulse_amplitude)

    def encode_batch(
        self,
        bits: torch.Tensor,
        positions: torch.Tensor,
        grid_size: int | Tuple[int, int],
    ) -> torch.Tensor:
        """Build localized pulse tensor (B, n_in, H, W) on a periodic 2D grid."""
        if isinstance(grid_size, int):
            H, W = grid_size, grid_size
        else:
            H, W = int(grid_size[0]), int(grid_size[1])

        B, n_in = bits.shape
        device = bits.device
        dtype = torch.float32
        pulses = torch.zeros((B, n_in, H, W), device=device, dtype=dtype)

        r = self.pulse_radius
        amp = self.pulse_amplitude
        b_idx = torch.arange(B, device=device).view(B, 1).expand(B, n_in)
        c_idx = torch.arange(n_in, device=device).view(1, n_in).expand(B, n_in)
        cy = positions[:, :, 0].to(device=device, dtype=torch.long)
        cx = positions[:, :, 1].to(device=device, dtype=torch.long)
        val = bits.to(device=device, dtype=dtype) * amp

        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if r > 0 and (dy * dy + dx * dx) > (r * r + 1):
                    continue
                yy = (cy + dy) % H
                xx = (cx + dx) % W
                pulses[b_idx, c_idx, yy, xx] = val
        return pulses

    def encode_single(
        self,
        bits: Sequence[float],
        positions: Sequence[Tuple[int, int]],
        grid_size: int | Tuple[int, int],
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Single-episode convenience wrapper returning (1, n_in, H, W)."""
        b_t = torch.tensor([list(bits)], dtype=torch.float32, device=device)
        p_t = torch.tensor([list(positions)], dtype=torch.long, device=device)
        return self.encode_batch(b_t, p_t, grid_size)

    @staticmethod
    def sample_positions(
        batch_size: int,
        n_in: int,
        grid_size: int | Tuple[int, int],
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Independently sample random (y, x) locations for each channel."""
        if isinstance(grid_size, int):
            H, W = grid_size, grid_size
        else:
            H, W = int(grid_size[0]), int(grid_size[1])
        gen_dev = generator.device if generator is not None else device
        ys = torch.randint(0, H, (batch_size, n_in), generator=generator, device=gen_dev)
        xs = torch.randint(0, W, (batch_size, n_in), generator=generator, device=gen_dev)
        pos = torch.stack([ys, xs], dim=-1)
        return pos.to(device) if device is not None else pos


def _rest_anchored(x: torch.Tensor, theta: torch.Tensor, sharpness: torch.Tensor) -> torch.Tensor:
    """Legacy rest-anchored sigmoid (kept for surrogate unit tests / experiments)."""
    rest = torch.sigmoid(-sharpness * theta)
    return F.relu(torch.sigmoid(sharpness * x) - rest) / (1.0 - rest)


class SurrogateActivation(torch.autograd.Function):
    """Legacy surrogate for experiments; the resistive bulk does not use it."""

    @staticmethod
    def forward(ctx, x, theta, sharpness, beta, height):
        ctx.save_for_backward(x)
        ctx.beta = beta
        ctx.height = height
        return _rest_anchored(x, theta, sharpness)

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        surrogate = ctx.height / (1.0 + ctx.beta * x.abs()) ** 2
        return grad_out * surrogate, None, None, None, None


class ExcitableMediaSimulator(nn.Module):
    """Soft resistive medium on a periodic 2D square lattice.

    State per channel:
      - u in [0, 1]: continuous potential (no all-or-none spike, no refractory cliff)
      - r: unused (kept zero for API compatibility)

    Bulk update (saturable resistive transport):
        inflow = sum_d g_d * u_neigh_d
        u(t+1) = inflow / (inflow + 1 + leak_gain * theta)
        sources (pulses) are held with u = max(u, pulse)

    Low default g keeps the isotropic lattice dark at distant ports; high g along a
    learned wire carries O(0.1) potential to the far end. Theta raises local damping
    (the gate). Binary fire/silent is decided only at ports (OutputDecoder).
    """

    def __init__(
        self,
        *,
        sharpness: float = 12.0,
        leak_gain: float = 1.0,
        # Legacy kwargs accepted for call-site compatibility.
        dt: float = 0.0,
        pulse_gain: float = 1.0,
        beta_r: float = 0.0,
        r_decay: float = 0.0,
        r_gain: float = 0.0,
    ):
        super().__init__()
        del dt  # unused; API compat
        self.final_sharpness = float(sharpness)
        self.surrogate_beta: Optional[float] = None
        self.surrogate_height: float = 0.3
        self.register_buffer("sharpness", torch.tensor(float(sharpness)), persistent=False)
        self.register_buffer("leak_gain", torch.tensor(float(leak_gain)))
        self.register_buffer("pulse_gain", torch.tensor(float(pulse_gain)))
        self.register_buffer("beta_r", torch.tensor(float(beta_r)))
        self.register_buffer("r_decay", torch.tensor(float(r_decay)))
        self.register_buffer("r_gain", torch.tensor(float(r_gain)))

    def set_sharpness(self, value: float) -> None:
        """API compatibility; bulk resistive physics does not use sharpness."""
        self.sharpness.fill_(float(value))

    def activate(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Legacy activation helper (not used by step_input)."""
        if self.surrogate_beta is not None and torch.is_grad_enabled():
            return SurrogateActivation.apply(
                x, theta, self.sharpness, float(self.surrogate_beta), float(self.surrogate_height)
            )
        return _rest_anchored(x, theta, self.sharpness)

    @staticmethod
    def _periodic_neighbors(u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (left, right, up, down) shifted views on a periodic 2D grid."""
        u_left = torch.roll(u, shifts=1, dims=-1)
        u_right = torch.roll(u, shifts=-1, dims=-1)
        u_up = torch.roll(u, shifts=1, dims=-2)
        u_down = torch.roll(u, shifts=-1, dims=-2)
        return u_left, u_right, u_up, u_down

    def step_input(
        self,
        u: torch.Tensor,
        r: torch.Tensor,
        g: torch.Tensor,
        theta: torch.Tensor,
        pulse: Optional[torch.Tensor] = None,
        r_decay_field: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance resistive channels by one synchronous step."""
        u_next, r_next, _ = self.step_input_with_drive(u, r, g, theta, pulse=pulse, r_decay_field=r_decay_field)
        return u_next, r_next

    def drive(
        self,
        u: torch.Tensor,
        r: torch.Tensor,
        g: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        """Neighbour inflow (linear in g); used as a coverage / routing auxiliary."""
        del r  # unused
        u_left, u_right, u_up, u_down = self._periodic_neighbors(u)
        return (
            g[:, :, 0] * u_left
            + g[:, :, 1] * u_right
            + g[:, :, 2] * u_up
            + g[:, :, 3] * u_down
        )

    def step_input_with_drive(
        self,
        u: torch.Tensor,
        r: torch.Tensor,
        g: torch.Tensor,
        theta: torch.Tensor,
        pulse: Optional[torch.Tensor] = None,
        r_decay_field: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """step_input that also returns neighbour inflow (linear in g)."""
        del r_decay_field
        inflow = self.drive(u, r, g, theta)
        damp = 1.0 + self.leak_gain * theta
        u_next = inflow / (inflow + damp)
        if pulse is not None:
            # Held sources / beacons: clamp the sourced cells up to the pulse amplitude.
            u_next = torch.maximum(u_next, self.pulse_gain * pulse)
        u_next = torch.clamp(u_next, 0.0, 1.0)
        r_next = torch.zeros_like(r)
        return u_next, r_next, inflow


class ReactionDiffusionMedium(ExcitableMediaSimulator):
    """Excitable reaction-diffusion medium (FitzHugh–Nagumo type) on the same periodic lattice.

    Same interface and learned fields as the resistive medium, with different physics:
      - u in [0, 1]: activator; r >= 0: slow inhibitor (recovery)
      - learned g_d scales diffusion toward each neighbour, theta sets the local excitation threshold

        lap   = sum_d g_d * (u_neigh_d - u)
        a     = theta - theta_shift                        (theta 0.5 -> threshold 0.25)
        u'    = u + dt * (diff * lap + k * u (1 - u) (u - a) - r)
        r'    = r + dt * eps * (u - gamma * r)
        sources (pulses) are held with u = max(u, pulse)

    Above threshold a cell fires all-or-none and its neighbours follow, so a pulse travels as a
    wave of constant height that leaves a refractory tail behind it. Weak coupling (low g) or a high
    threshold stops it: propagation failure is the gate, rather than resistive decay.
    """

    # Defaults put a fresh model's A wiring at the edge of propagation: uniform g 0.4 (theta 0.5) carries
    # no wave, g 0.5 does (34 cells by tick ~90), and so does theta 0.42; B's flood (g 0.65) crosses 34
    # cells by tick ~69. A fresh model lights ~34% of the grid and fires ~1/4 of its outputs.
    # (diff 0.8 / theta_shift 0.3 flooded the grid, run 398c; diff 0.6-0.8 / 0.22 stays dark, with
    # gradients ~1e4x smaller.) 4 Euler steps of 0.25 per tick keep the update stable up to g_max.
    def __init__(self, *, diff: float = 0.7, k: float = 8.0, eps: float = 0.05, gamma: float = 1.0,
                 dt: float = 0.25, theta_shift: float = 0.25, substeps: int = 4, **kw):
        super().__init__(**kw)
        self.register_buffer("diff", torch.tensor(float(diff)))
        self.register_buffer("k", torch.tensor(float(k)))
        self.register_buffer("eps", torch.tensor(float(eps)))
        self.register_buffer("gamma", torch.tensor(float(gamma)))
        self.register_buffer("rd_dt", torch.tensor(float(dt)))
        self.register_buffer("theta_shift", torch.tensor(float(theta_shift)))
        self.substeps = int(substeps)  # Euler steps of length dt per lattice tick

    def step_input_with_drive(self, u, r, g, theta, pulse=None, r_decay_field=None):
        del r_decay_field
        a = theta - self.theta_shift
        gsum = g.sum(dim=2)
        inflow = None
        for _ in range(self.substeps):
            inflow = self.drive(u, r, g, theta)
            lap = inflow - gsum * u
            react = self.k * u * (1.0 - u) * (u - a)
            u, r = u + self.rd_dt * (self.diff * lap + react - r), r + self.rd_dt * self.eps * (u - self.gamma * r)
            if pulse is not None:
                u = torch.maximum(u, self.pulse_gain * pulse)
            u = torch.clamp(u, 0.0, 1.0)
            r = torch.clamp(r, min=0.0)
        return u, r, inflow


class NoMedium(ExcitableMediaSimulator):
    """Ablation: no medium. Nothing travels between cells: each tick u is only the held sources (beacons,
    A's and B's pulses), so the CA sees each input at its own site and must carry everything else itself,
    in its hidden state. The router reads P and S from a CA hidden channel instead (see WaveguideRouter)."""

    def step_input_with_drive(self, u, r, g, theta, pulse=None, r_decay_field=None):
        del r_decay_field
        inflow = self.drive(u, r, g, theta)  # what the medium would carry; returned only for the coverage aux
        u_next = self.pulse_gain * pulse if pulse is not None else torch.zeros_like(u)
        return torch.clamp(u_next, 0.0, 1.0), torch.zeros_like(r), inflow


MEDIA = {"resistive": ExcitableMediaSimulator, "reaction_diffusion": ReactionDiffusionMedium, "none": NoMedium}
