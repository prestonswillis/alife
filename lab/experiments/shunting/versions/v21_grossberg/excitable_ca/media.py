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


def _gaussian_surround_kernel(
    radius: int,
    sigma: float,
    exclude_radius: int = 1,
) -> torch.Tensor:
    """Isotropic off-surround weights on a (2R+1)^2 patch.

    Grossberg on-center/off-surround anatomy: the inhibitory surround is
    *wider* than the excitatory center. Cells with Chebyshev distance
    ``<= exclude_radius`` (the on-center neighbourhood, including self) get
    weight 0 so they are not also the strongest inhibitors. Unnormalized
    Gaussian so a dense sheet recruits far more inhibitory mass than a thin
    wire; ``shunt_k`` scales the amplitude.
    """
    r = int(radius)
    if r <= 0:
        return torch.zeros(1, 1, 1, 1)
    yy, xx = torch.meshgrid(
        torch.arange(-r, r + 1, dtype=torch.float32),
        torch.arange(-r, r + 1, dtype=torch.float32),
        indexing="ij",
    )
    dist2 = yy * yy + xx * xx
    cheb = torch.maximum(yy.abs(), xx.abs())
    sig = max(float(sigma), 1e-6)
    w = torch.exp(-dist2 / (2.0 * sig * sig))
    w = torch.where(cheb <= float(exclude_radius), torch.zeros_like(w), w)
    return w.view(1, 1, 2 * r + 1, 2 * r + 1)


class ExcitableMediaSimulator(nn.Module):
    """Soft Grossberg medium on a periodic 2D square lattice.

    State per channel:
      - u in [0, 1]: continuous potential (no all-or-none spike, no refractory cliff)
      - r: unused (kept zero for API compatibility)

    Bulk update — Grossberg (1973) shunting on-center / off-surround ODE:

        I+ = center_k * f(u) + sum_d g_d * f(u_neigh_d)   # on-center (+ config wires)
        I- = shunt_k * (W_surround * f(u))                # wider isotropic off-surround
        A  = 1 + leak_gain * theta                        # passive leak
        du/dt = -A u + (B - u) I+ - u I-                  # B = 1, E_inh = 0

    Each tick freezes I+, I- and integrates the linear ODE exactly for duration ``dt``:

        u∞ = I+ / (A + I+ + I-)
        u(t+dt) = u∞ + (u - u∞) exp(-(A + I+ + I-) dt)

    ``f`` is the signal function (identity or square / faster-than-linear). Sources
    (pulses) are held with u = max(u, pulse). Binary fire/silent is decided only at
    ports (OutputDecoder).
    """

    def __init__(
        self,
        *,
        sharpness: float = 12.0,
        leak_gain: float = 1.0,
        shunt_k: float = 0.0,
        shunt_radius: int = 3,
        shunt_sigma: Optional[float] = None,
        shunt_exclude_radius: int = 1,
        center_k: float = 0.0,
        signal: str = "identity",  # "identity" | "square" (Grossberg faster-than-linear)
        dt: float = 1.0,
        pulse_gain: float = 1.0,
        beta_r: float = 0.0,
        r_decay: float = 0.0,
        r_gain: float = 0.0,
    ):
        super().__init__()
        if signal not in ("identity", "square"):
            raise ValueError(f"signal must be 'identity' or 'square', got {signal!r}")
        self.final_sharpness = float(sharpness)
        self.surrogate_beta: Optional[float] = None
        self.surrogate_height: float = 0.3
        self.signal = str(signal)
        self.register_buffer("sharpness", torch.tensor(float(sharpness)), persistent=False)
        self.register_buffer("leak_gain", torch.tensor(float(leak_gain)))
        self.register_buffer("dt", torch.tensor(float(dt)), persistent=False)
        # Hyperparameters (not learned); persistent=False so brief seeds still load.
        self.register_buffer("shunt_k", torch.tensor(float(shunt_k)), persistent=False)
        self.register_buffer("center_k", torch.tensor(float(center_k)), persistent=False)
        self.shunt_radius = int(shunt_radius)
        self.shunt_exclude_radius = int(shunt_exclude_radius)
        sig = float(shunt_sigma) if shunt_sigma is not None else max(self.shunt_radius / 2.0, 0.5)
        self.shunt_sigma = float(sig)
        self.register_buffer(
            "shunt_kernel",
            _gaussian_surround_kernel(self.shunt_radius, self.shunt_sigma, self.shunt_exclude_radius),
            persistent=False,
        )
        self.register_buffer("pulse_gain", torch.tensor(float(pulse_gain)))
        self.register_buffer("beta_r", torch.tensor(float(beta_r)))
        self.register_buffer("r_decay", torch.tensor(float(r_decay)))
        self.register_buffer("r_gain", torch.tensor(float(r_gain)))

    def set_sharpness(self, value: float) -> None:
        """API compatibility; bulk resistive physics does not use sharpness."""
        self.sharpness.fill_(float(value))

    def set_shunt(
        self,
        *,
        shunt_k: Optional[float] = None,
        center_k: Optional[float] = None,
        shunt_radius: Optional[int] = None,
        shunt_sigma: Optional[float] = None,
        shunt_exclude_radius: Optional[int] = None,
        signal: Optional[str] = None,
        dt: Optional[float] = None,
    ) -> None:
        """Update on-center / off-surround hyperparameters in place."""
        if shunt_k is not None:
            self.shunt_k.fill_(float(shunt_k))
        if center_k is not None:
            self.center_k.fill_(float(center_k))
        if dt is not None:
            self.dt.fill_(float(dt))
        if signal is not None:
            if signal not in ("identity", "square"):
                raise ValueError(f"signal must be 'identity' or 'square', got {signal!r}")
            self.signal = str(signal)
        rebuild = False
        if shunt_radius is not None and int(shunt_radius) != self.shunt_radius:
            self.shunt_radius = int(shunt_radius)
            rebuild = True
        if shunt_sigma is not None and float(shunt_sigma) != self.shunt_sigma:
            self.shunt_sigma = float(shunt_sigma)
            rebuild = True
        if shunt_exclude_radius is not None and int(shunt_exclude_radius) != self.shunt_exclude_radius:
            self.shunt_exclude_radius = int(shunt_exclude_radius)
            rebuild = True
        if rebuild:
            kern = _gaussian_surround_kernel(
                self.shunt_radius, self.shunt_sigma, self.shunt_exclude_radius
            )
            self.register_buffer("shunt_kernel", kern.to(device=self.shunt_kernel.device), persistent=False)

    def activate(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Legacy activation helper (not used by step_input)."""
        if self.surrogate_beta is not None and torch.is_grad_enabled():
            return SurrogateActivation.apply(
                x, theta, self.sharpness, float(self.surrogate_beta), float(self.surrogate_height)
            )
        return _rest_anchored(x, theta, self.sharpness)

    def _signal(self, u: torch.Tensor) -> torch.Tensor:
        """Grossberg signal function f(u)."""
        if self.signal == "square":
            return u * u
        return u

    @staticmethod
    def _periodic_neighbors(u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (left, right, up, down) shifted views on a periodic 2D grid."""
        u_left = torch.roll(u, shifts=1, dims=-1)
        u_right = torch.roll(u, shifts=-1, dims=-1)
        u_up = torch.roll(u, shifts=1, dims=-2)
        u_down = torch.roll(u, shifts=-1, dims=-2)
        return u_left, u_right, u_up, u_down

    def _surround_inhibition(self, s: torch.Tensor) -> torch.Tensor:
        """Off-surround inhibitory conductance: shunt_k * (W_sur * s), periodic."""
        if float(self.shunt_k) == 0.0 or self.shunt_radius <= 0:
            return torch.zeros_like(s)
        r = self.shunt_radius
        # Circular pad then depthwise-style conv (same kernel on every channel).
        s_pad = F.pad(s, (r, r, r, r), mode="circular")
        B, C, H, W = s.shape
        flat = s_pad.reshape(B * C, 1, H + 2 * r, W + 2 * r)
        kern = self.shunt_kernel.to(device=s.device, dtype=s.dtype)
        out = F.conv2d(flat, kern)
        return self.shunt_k * out.reshape(B, C, H, W)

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
        del r, theta  # unused
        s = self._signal(u)
        u_left, u_right, u_up, u_down = self._periodic_neighbors(s)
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
        """One Grossberg OCOS ODE tick (exact integrate); returns I+ as drive aux."""
        del r_decay_field
        s = self._signal(u)
        s_left, s_right, s_up, s_down = self._periodic_neighbors(s)
        # On-center: recurrent self + config/learned directional excitatory conductances.
        i_plus = (
            self.center_k * s
            + g[:, :, 0] * s_left
            + g[:, :, 1] * s_right
            + g[:, :, 2] * s_up
            + g[:, :, 3] * s_down
        )
        # Off-surround inhibitory conductance (reversal E_inh = 0).
        i_minus = self._surround_inhibition(s)
        # Passive leak A; Grossberg: du/dt = -A u + (B-u) I+ - u I-  with B = 1.
        leak = 1.0 + self.leak_gain * theta
        rate = leak + i_plus + i_minus
        u_inf = i_plus / rate.clamp_min(1e-8)
        # Exact solution of the linear ODE over duration dt with frozen I+, I-.
        u_next = u_inf + (u - u_inf) * torch.exp(-rate * self.dt)
        if pulse is not None:
            # Held sources / beacons: clamp the sourced cells up to the pulse amplitude.
            u_next = torch.maximum(u_next, self.pulse_gain * pulse)
        u_next = torch.clamp(u_next, 0.0, 1.0)
        r_next = torch.zeros_like(r)
        return u_next, r_next, i_plus
