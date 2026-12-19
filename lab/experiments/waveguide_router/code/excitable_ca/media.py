"""Fixed-rule excitable-media simulator and spatial input encoder (V1.0).

All spatial boundaries are periodic (2D torus). Input channels evolve
independently with zero cross-channel coupling. Output channels use fixed
isotropic propagation, fixed threshold, and fixed refractory dynamics.

Neither InputEncoder nor ExcitableMediaSimulator has trainable parameters.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn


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
        """Build localized pulse tensor (B, n_in, H, W) on a periodic 2D grid.

        Args:
            bits: (B, n_in) binary values in {0, 1} (or float >= 0).
            positions: (B, n_in, 2) integer (y, x) centers in [0, H) x [0, W).
            grid_size: int H (square HxH) or (H, W).
        """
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
        """Independently sample random (y, x) locations for each input channel."""
        if isinstance(grid_size, int):
            H, W = grid_size, grid_size
        else:
            H, W = int(grid_size[0]), int(grid_size[1])
        gen_dev = generator.device if generator is not None else device
        ys = torch.randint(0, H, (batch_size, n_in), generator=generator, device=gen_dev)
        xs = torch.randint(0, W, (batch_size, n_in), generator=generator, device=gen_dev)
        pos = torch.stack([ys, xs], dim=-1)
        return pos.to(device) if device is not None else pos


class ExcitableMediaSimulator(nn.Module):
    """Fixed-rule excitable-media dynamics on a periodic 2D square lattice.

    State per channel:
      - u in [0, 1]: continuous excitation potential
      - r in [0, 1]: continuous refractory state

    Input media update (per channel, strictly independent):
        coupling = g_L * u_L + g_R * u_R + g_U * u_U + g_D * u_D
        u(t+1) = sigmoid(sharpness * (coupling - theta - beta_r * r + pulse_gain * pulse))
        r(t+1) = clamp(r_decay * r + r_gain * u, 0, 1)

    Output media update (fixed isotropic conductance, fixed threshold, fixed refractory):
        coupling = g_out * (u_L + u_R + u_U + u_D)
        u(t+1) = sigmoid(sharpness_out * (coupling + drive - theta_out - beta_r_out * r))
        r(t+1) = clamp(r_decay_out * r + r_gain_out * u, 0, 1)

    All physics constants are non-trainable buffers.
    """

    def __init__(
        self,
        *,
        sharpness: float = 12.0,
        beta_r: float = 2.5,
        r_decay: float = 0.72,
        r_gain: float = 0.65,
        pulse_gain: float = 1.4,
        g_out: float = 0.72,
        theta_out: float = 0.52,
        beta_r_out: float = 2.5,
        r_decay_out: float = 0.75,
        r_gain_out: float = 0.65,
        sharpness_out: float = 12.0,
    ):
        super().__init__()
        self.register_buffer("sharpness", torch.tensor(float(sharpness)))
        self.register_buffer("beta_r", torch.tensor(float(beta_r)))
        self.register_buffer("r_decay", torch.tensor(float(r_decay)))
        self.register_buffer("r_gain", torch.tensor(float(r_gain)))
        self.register_buffer("pulse_gain", torch.tensor(float(pulse_gain)))

        self.register_buffer("g_out", torch.tensor(float(g_out)))
        self.register_buffer("theta_out", torch.tensor(float(theta_out)))
        self.register_buffer("beta_r_out", torch.tensor(float(beta_r_out)))
        self.register_buffer("r_decay_out", torch.tensor(float(r_decay_out)))
        self.register_buffer("r_gain_out", torch.tensor(float(r_gain_out)))
        self.register_buffer("sharpness_out", torch.tensor(float(sharpness_out)))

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
        """Advance independent input excitable channels by one synchronous step.

        Args:
            u: (B, n_in, H, W) excitation potential.
            r: (B, n_in, H, W) refractory state.
            g: (B, n_in, 4, H, W) directional conductances (Left, Right, Up, Down) in [0, 1].
            theta: (B, n_in, H, W) local activation threshold.
            pulse: optional (B, n_in, H, W) external excitation injection.
            r_decay_field: optional (B, n_in, H, W) refractory decay override (ablation only).
        """
        u_left, u_right, u_up, u_down = self._periodic_neighbors(u)
        coupling = (
            g[:, :, 0] * u_left
            + g[:, :, 1] * u_right
            + g[:, :, 2] * u_up
            + g[:, :, 3] * u_down
        )
        pre = coupling - theta - self.beta_r * r
        if pulse is not None:
            pre = pre + self.pulse_gain * pulse
        u_next = torch.sigmoid(self.sharpness * pre)
        decay = self.r_decay if r_decay_field is None else r_decay_field
        r_next = torch.clamp(decay * r + self.r_gain * u, 0.0, 1.0)
        return u_next, r_next

    def step_output(
        self,
        u: torch.Tensor,
        r: torch.Tensor,
        drive: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance independent output excitable channels with fixed dynamics.

        Args:
            u: (B, n_out, H, W) output excitation potential.
            r: (B, n_out, H, W) output refractory state.
            drive: (B, n_out, H, W) local excitation drive e_C in [0, 1] from HiddenCA.
        """
        u_left, u_right, u_up, u_down = self._periodic_neighbors(u)
        coupling = self.g_out * (u_left + u_right + u_up + u_down)
        pre = coupling + drive - self.theta_out - self.beta_r_out * r
        u_next = torch.sigmoid(self.sharpness_out * pre)
        r_next = torch.clamp(self.r_decay_out * r + self.r_gain_out * u, 0.0, 1.0)
        return u_next, r_next
