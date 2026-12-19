"""Fixed-rule excitable-media simulator and spatial input encoder.

All spatial boundaries are periodic (2D torus). Every physics constant is a
non-trainable buffer.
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
    rest = torch.sigmoid(-sharpness * theta)
    return F.relu(torch.sigmoid(sharpness * x) - rest) / (1.0 - rest)


class SurrogateActivation(torch.autograd.Function):
    """Sharp excitable activation forward, smooth surrogate derivative backward.

    The standard fix for training spiking networks through all-or-none spikes (e.g. SuperSpike,
    Zenke & Ganguli 2018): the forward pass is the real medium, so results are exact, but the
    backward pass replaces d(activation)/dx with

        height / (1 + beta * |x|)^2        (peak `height` at threshold, x = 0)

    which stays non-zero for cells near but below threshold. `height` is the usual dampening
    factor (~0.3, e.g. Bellec et al. 2018): each cell passes gradient back to four neighbours,
    so at height 1 the backward gain per tick is up to ~4 * g ~ 2.6 and gradients explode over
    hundreds of ticks (measured ~1e7 here); at 0.3 they stay O(0.1-1) in every network. Gradient therefore flows through
    cells that almost fired, including after a wave has died, instead of vanishing on the flat
    parts of the sharp sigmoid. Smaller beta = wider surrogate (reaches cells further from
    threshold). Gradient through theta's resting-offset term is dropped (it is ~0.0025 at
    sharpness 12); theta still gets its full gradient through x.
    """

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
    """Fixed-rule excitable-media dynamics on a periodic 2D square lattice.

    State per channel:
      - u in [0, 1]: continuous excitation potential
      - r in [0, 1]: continuous refractory state

    Update:
        coupling = g_L * u_L + g_R * u_R + g_U * u_U + g_D * u_D
        x        = coupling - theta - beta_r * r + pulse_gain * pulse
        u(t+1)   = activate(x, theta)
        r(t+1)   = clamp(r_decay * r + r_gain * u, 0, 1)

    activate is a sigmoid with its resting value subtracted:
        activate(x, theta) = relu(sigmoid(s x) - sigmoid(-s theta)) / (1 - sigmoid(-s theta))
    A cell at rest (no coupling, no refractoriness: x = -theta) outputs exactly 0 at every
    sharpness s, so a softened medium cannot ignite from its own resting leak. Excited cells
    still reach 1. As s grows this becomes the plain sharp sigmoid (at s = 12, theta = 0.5 the
    resting value it removes is 0.0025).

    sharpness is not saved with the model; the medium runs at final_sharpness for training,
    evaluation and viewing (set_sharpness exists for experiments). Training gradients come
    from SurrogateActivation when surrogate_beta is set.
    """

    def __init__(
        self,
        *,
        sharpness: float = 12.0,
        beta_r: float = 2.5,
        r_decay: float = 0.72,
        r_gain: float = 0.65,
        pulse_gain: float = 1.4,
    ):
        super().__init__()
        self.final_sharpness = float(sharpness)
        # None: exact gradients. A float: surrogate-gradient width (see SurrogateActivation).
        self.surrogate_beta: Optional[float] = None
        self.surrogate_height: float = 0.3
        self.register_buffer("sharpness", torch.tensor(float(sharpness)), persistent=False)
        self.register_buffer("beta_r", torch.tensor(float(beta_r)))
        self.register_buffer("r_decay", torch.tensor(float(r_decay)))
        self.register_buffer("r_gain", torch.tensor(float(r_gain)))
        self.register_buffer("pulse_gain", torch.tensor(float(pulse_gain)))

    def set_sharpness(self, value: float) -> None:
        self.sharpness.fill_(float(value))

    def activate(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Rest-anchored sigmoid: 0 at rest (x = -theta) for any sharpness, 1 when strongly driven.

        With surrogate_beta set (training), the forward value is unchanged but the backward pass
        uses a smooth surrogate derivative instead of the sharp sigmoid's (see SurrogateActivation).
        """
        if self.surrogate_beta is not None and torch.is_grad_enabled():
            return SurrogateActivation.apply(x, theta, self.sharpness, float(self.surrogate_beta), float(self.surrogate_height))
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
        """Advance excitable channels by one synchronous step."""
        u_next, r_next, _ = self.step_input_with_drive(u, r, g, theta, pulse=pulse, r_decay_field=r_decay_field)
        return u_next, r_next

    def drive(
        self,
        u: torch.Tensor,
        r: torch.Tensor,
        g: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        """Pre-activation drive from neighbours (coupling - theta - beta_r * r), excluding external pulses.

        Linear in g and theta, so unlike the saturated output u it keeps a gradient
        whether a cell is firing hard or resting.
        """
        u_left, u_right, u_up, u_down = self._periodic_neighbors(u)
        coupling = (
            g[:, :, 0] * u_left
            + g[:, :, 1] * u_right
            + g[:, :, 2] * u_up
            + g[:, :, 3] * u_down
        )
        return coupling - theta - self.beta_r * r

    def step_input_with_drive(
        self,
        u: torch.Tensor,
        r: torch.Tensor,
        g: torch.Tensor,
        theta: torch.Tensor,
        pulse: Optional[torch.Tensor] = None,
        r_decay_field: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """step_input that also returns the neighbour drive that produced u_next."""
        drive = self.drive(u, r, g, theta)
        pre = drive
        if pulse is not None:
            pre = pre + self.pulse_gain * pulse
        u_next = self.activate(pre, theta)
        decay = self.r_decay if r_decay_field is None else r_decay_field
        r_next = torch.clamp(decay * r + self.r_gain * u, 0.0, 1.0)
        return u_next, r_next, drive
