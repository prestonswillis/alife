"""Fixed FitzHugh-Nagumo excitable medium (no learned parameters).

u: fast activator, v: slow recovery variable.

    u_t = u - u^3/3 - v + I + D * lap(u)
    v_t = eps * (u + a - b * v)

Diffusion uses the 5-point Laplacian with replicate (no-flux) boundaries.
Explicit Euler with substeps; the effective step per tick is FHN_DT.

This module is standalone: it does not touch CargoCNN or the training path.
"""

import functools

import torch
import torch.nn.functional as F

FHN_A = 0.7
FHN_B = 0.8
FHN_EPS = 0.08
FHN_D = 0.22
FHN_DT = 7.5        # one tick (~5-tick refractory period at FHN_EPS=0.08)
FHN_SUBSTEPS = 50   # Euler substeps per tick (h = FHN_DT / FHN_SUBSTEPS = 0.15)

# Viewer encoding: the medium state lives in (h0, h1) with rest at 0.
DISPLAY_U_SCALE = 3.0   # h0 = (u - u*) / DISPLAY_U_SCALE  (pulse peaks near +0.6..0.9)
DISPLAY_V_SCALE = 1.5   # h1 = (v - v*) / DISPLAY_V_SCALE

_LAP_KERNEL = torch.tensor([[0.0, 1.0, 0.0],
                            [1.0, -4.0, 1.0],
                            [0.0, 1.0, 0.0]])
_kernel_cache = {}


def _lap_kernel(device, dtype):
    key = (str(device), dtype)
    kernel = _kernel_cache.get(key)
    if kernel is None:
        kernel = _LAP_KERNEL.to(device=device, dtype=dtype).view(1, 1, 3, 3)
        _kernel_cache[key] = kernel
    return kernel


@functools.lru_cache(maxsize=None)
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
    """5-point Laplacian over the last two dims, with replicate (no-flux) boundaries.

    Accepts (H, W) or a batch (B, H, W).
    """
    kernel = _lap_kernel(u.device, u.dtype)
    H, W = u.shape[-2:]
    padded = F.pad(u.reshape(-1, 1, H, W), (1, 1, 1, 1), mode="replicate")
    return F.conv2d(padded, kernel).reshape(u.shape)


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


def grad_phi(phi):
    """Central-difference gradient (gy, gx) over the last two dims (replicate pad)."""
    H, W = phi.shape[-2:]
    p = F.pad(phi.reshape(-1, 1, H, W), (1, 1, 1, 1), mode="replicate")
    gx = (0.5 * (p[:, :, 1:-1, 2:] - p[:, :, 1:-1, :-2])).reshape(phi.shape)
    gy = (0.5 * (p[:, :, 2:, 1:-1] - p[:, :, :-2, 1:-1])).reshape(phi.shape)
    return gy, gx


def upwind_advect(u, vy, vx):
    """First-order upwind advection -(vy * du/dy + vx * du/dx) over the last two dims."""
    H, W = u.shape[-2:]
    p = F.pad(u.reshape(-1, 1, H, W), (1, 1, 1, 1), mode="replicate")
    c = p[:, :, 1:-1, 1:-1]
    du_bwd_x = (c - p[:, :, 1:-1, :-2]).reshape(u.shape)
    du_fwd_x = (p[:, :, 1:-1, 2:] - c).reshape(u.shape)
    du_bwd_y = (c - p[:, :, :-2, 1:-1]).reshape(u.shape)
    du_fwd_y = (p[:, :, 2:, 1:-1] - c).reshape(u.shape)
    ax = torch.clamp(vx, min=0.0) * du_bwd_x + torch.clamp(vx, max=0.0) * du_fwd_x
    ay = torch.clamp(vy, min=0.0) * du_bwd_y + torch.clamp(vy, max=0.0) * du_fwd_y
    return -(ax + ay)


def step_guided(u, v, phi, stimulus=None, *, alpha=0.8, gate_thresh=0.12, gate_temp=0.06,
                dt=FHN_DT, substeps=FHN_SUBSTEPS, D=FHN_D, a=FHN_A, b=FHN_B, eps=FHN_EPS):
    """Advance (u, v) along a potential field `phi` with a smooth |grad phi| gate.

    Where |grad phi| > gate_thresh, the medium is excitable and packets descend
    -grad(phi) via upwind advection. Where |grad phi| is flat, excitation is damped
    back toward rest so packets stay confined to the gradient track.
    """
    gy, gx = grad_phi(phi)
    gmag = torch.sqrt(gx * gx + gy * gy + 1e-8)
    gate = torch.sigmoid((gmag - gate_thresh) / gate_temp)
    scale = alpha * gate / (gmag + 0.15)
    vy = -scale * gy
    vx = -scale * gx
    u0, _ = rest_state(a, b)
    h = dt / substeps
    for _ in range(substeps):
        diff = D * laplacian(u)
        adv = upwind_advect(u, vy, vx)
        du = gate * (u - u ** 3 / 3.0 - v + diff) + adv - (1.0 - gate) * 1.5 * (u - u0)
        if stimulus is not None:
            du = du + stimulus
        dv = eps * (u + a - b * v)
        u = u + h * du
        v = v + h * dv
    return u, v


def encode(u, v):
    """(u, v) -> (2, H, W) display state with rest at 0."""
    u0, v0 = rest_state()
    return torch.stack([(u - u0) / DISPLAY_U_SCALE, (v - v0) / DISPLAY_V_SCALE])


def decode(hidden):
    """(2, H, W) display state -> (u, v)."""
    u0, v0 = rest_state()
    return hidden[0] * DISPLAY_U_SCALE + u0, hidden[1] * DISPLAY_V_SCALE + v0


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
