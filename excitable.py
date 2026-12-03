"""Fixed FitzHugh-Nagumo excitable medium (no learned parameters).

u: fast activator, v: slow recovery variable.

    u_t = u - u^3/3 - v + I + D * lap(u)
    v_t = eps * (u + a - b * v)

Diffusion uses the 5-point Laplacian with replicate (no-flux) boundaries.
Explicit Euler with substeps; the effective step per tick is FHN_DT.

This module is standalone: it does not touch CargoCNN or the training path.
"""

import torch
import torch.nn.functional as F

FHN_A = 0.7
FHN_B = 0.8
FHN_EPS = 0.08
FHN_D = 1.0
FHN_DT = 0.1        # one tick
FHN_SUBSTEPS = 4    # Euler substeps per tick (h = FHN_DT / FHN_SUBSTEPS)

_LAP_KERNEL = torch.tensor([[0.0, 1.0, 0.0],
                            [1.0, -4.0, 1.0],
                            [0.0, 1.0, 0.0]])


def rest_state(a=FHN_A, b=FHN_B):
    """Resting fixed point (u*, v*) of the reaction terms, found by Newton's method."""
    u = -1.0
    for _ in range(100):
        f = u - u ** 3 / 3.0 - (u + a) / b
        df = 1.0 - u ** 2 - 1.0 / b
        u -= f / df
    v = (u + a) / b
    return u, v


def laplacian(u):
    """5-point Laplacian of a 2D field with replicate (no-flux) boundaries."""
    kernel = _LAP_KERNEL.to(device=u.device, dtype=u.dtype).view(1, 1, 3, 3)
    padded = F.pad(u.view(1, 1, *u.shape), (1, 1, 1, 1), mode="replicate")
    return F.conv2d(padded, kernel).view(u.shape)


def step(u, v, stimulus=None, *, dt=FHN_DT, substeps=FHN_SUBSTEPS, D=FHN_D,
         a=FHN_A, b=FHN_B, eps=FHN_EPS):
    """Advance (u, v) by one tick. `stimulus` is an additive current on u."""
    h = dt / substeps
    for _ in range(substeps):
        du = u - u ** 3 / 3.0 - v + D * laplacian(u)
        if stimulus is not None:
            du = du + stimulus
        dv = eps * (u + a - b * v)
        u = u + h * du
        v = v + h * dv
    return u, v


def rest_field(size, device=None, dtype=torch.float32):
    """A (size, size) field at rest, returned as (u, v)."""
    u0, v0 = rest_state()
    u = torch.full((size, size), u0, device=device, dtype=dtype)
    v = torch.full((size, size), v0, device=device, dtype=dtype)
    return u, v


def point_stimulus(size, amplitude, center, radius=1, device=None, dtype=torch.float32):
    """Additive current `amplitude` in a small square around `center`."""
    s = torch.zeros((size, size), device=device, dtype=dtype)
    cy, cx = center
    s[max(0, cy - radius):cy + radius + 1, max(0, cx - radius):cx + radius + 1] = amplitude
    return s
