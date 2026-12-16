"""Server-side lattice compositor — mirrors main.Renderer.render overlays (no OpenGL)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# Port palette (RGB 0..1). Keep in step with --c-a/--c-b/--c-p/--c-s in static/style.css.
WAVE_A = (0.204, 0.827, 0.600)  # A's channel wave: emerald #34d399
WAVE_B = (0.071, 0.074, 0.078)  # B's channel wave: silver #b4bcc6 at 10%, kept subtle under A's wave
P_GLOW = (0.984, 0.443, 0.522)  # rose #fb7185
S_GLOW = (0.753, 0.518, 0.988)  # violet #c084fc
THETA_MID = 0.50


def conduction_map(g: torch.Tensor, theta: torch.Tensor):
    """g: (4,H,W), theta: (H,W) — same helper as main.py."""
    single = g > theta.unsqueeze(0)
    pairs = torch.stack([g[a] + g[b] for a, b in ((0, 2), (0, 3), (1, 2), (1, 3), (0, 1), (2, 3))])
    pair_only = (~single.any(dim=0)) & (pairs > theta.unsqueeze(0)).any(dim=0)
    s = single.to(g.dtype)
    flow_x = s[0] - s[1]
    flow_y = s[2] - s[3]
    return single, pair_only, flow_x, flow_y


def scaled_conductance(g: torch.Tensor, theta: torch.Tensor, *, leak_gain: float, g_max: float, theta_min: float):
    """Coupling the resistive medium actually applies (V3).

    u(t+1) = inflow / (inflow + 1 + leak*theta), inflow = sum_e g_e * u_neighbour_e, so each edge's
    weight relative to the cell's damping is k_e = g_e / (1 + leak*theta).
    g: (4,H,W) from (left, right, up, down); theta: (H,W).
    Returns k (4,H,W), cell sum K (H,W), net flow fx/fy (H,W), and K's largest possible value.
    """
    damp = 1.0 + leak_gain * theta
    k = g / damp.unsqueeze(0)
    K = k.sum(dim=0)
    fx = k[0] - k[1]  # inflow from the left more than the right: signal moves +x
    fy = k[2] - k[3]
    k_ref = 4.0 * g_max / (1.0 + leak_gain * theta_min)
    return k, K, fx, fy, k_ref


_HEAT_STOPS = torch.tensor([  # dark → purple → red → orange → pale yellow (magma-like)
    [0.02, 0.02, 0.06],
    [0.28, 0.07, 0.42],
    [0.71, 0.21, 0.37],
    [0.98, 0.55, 0.25],
    [0.99, 0.93, 0.66],
])


def heat_colormap(level: torch.Tensor) -> torch.Tensor:
    """level (H,W) in 0..1 -> (3,H,W) RGB on a magma-like ramp."""
    n = _HEAT_STOPS.shape[0] - 1
    x = level.clamp(0.0, 1.0) * n
    i0 = x.floor().clamp(max=n - 1).long()
    t = (x - i0.to(x.dtype)).unsqueeze(0)
    c0 = _HEAT_STOPS[i0].permute(2, 0, 1)
    c1 = _HEAT_STOPS[i0 + 1].permute(2, 0, 1)
    return c0 * (1.0 - t) + c1 * t


def vector_field_samples(fx, fy, *, stride: int, min_frac: float = 0.06):
    """Grid of (py, px, vx, vy) with |v| in 0..1 relative to the strongest bias in the frame."""
    if hasattr(fx, "detach"):
        fx = fx.detach().float().cpu().numpy()
        fy = fy.detach().float().cpu().numpy()
    H, W = int(fx.shape[0]), int(fx.shape[1])
    mag = (fx * fx + fy * fy) ** 0.5
    top = float(mag.max()) or 1.0
    out = []
    for py in range(stride // 2, H, stride):
        for px in range(stride // 2, W, stride):
            m = float(mag[py, px]) / top
            if m < min_frac:
                continue
            out.append((py, px, float(fx[py, px]) / top, float(fy[py, px]) / top))
    return out


def conduction_arrow_samples(fx, fy, *, stride: int | None = None, min_mag: float = 0.5):
    if hasattr(fx, "detach"):
        fx = fx.detach().float().cpu().numpy()
        fy = fy.detach().float().cpu().numpy()
    H, W = int(fx.shape[0]), int(fx.shape[1])
    step = max(1, int(stride) if stride is not None else max(1, H // 32))
    out = []
    for py in range(step // 2, H, step):
        for px in range(step // 2, W, step):
            vx = float(fx[py, px])
            vy = float(fy[py, px])
            mag = (vx * vx + vy * vy) ** 0.5
            if mag < float(min_mag):
                continue
            out.append((py, px, vx / mag, vy / mag))
    return out


def compose_rgba(
    sim: Dict[str, Any],
    *,
    waves: bool = True,
    port_glow: bool = True,
    threshold: bool = False,
    modulation: bool = False,
    conducts: bool = False,
) -> Tuple[np.ndarray, List[Tuple[int, int, float, float]], Dict[str, str]]:
    """Return (H,W,4) uint8 RGBA, arrow samples, and HUD range strings."""
    H = int(sim["u"].shape[0])
    image = torch.zeros((4, H, H), dtype=torch.float32)
    image[0], image[1], image[2], image[3] = 0.05, 0.065, 0.095, 1.0
    notes: Dict[str, str] = {}
    arrows: List[Tuple[int, int, float, float]] = []

    u = torch.as_tensor(sim["u"], dtype=torch.float32)
    u_b = torch.as_tensor(sim["u_b"], dtype=torch.float32)
    g = torch.as_tensor(sim["g"], dtype=torch.float32)
    theta = torch.as_tensor(sim["theta"], dtype=torch.float32)
    mod = torch.as_tensor(sim["mod_delta"], dtype=torch.float32)

    if threshold:
        mid = THETA_MID
        span = max(0.005, float((theta - mid).abs().max()))
        below = ((mid - theta) / span).clamp(0.0, 1.0)
        above = ((theta - mid) / span).clamp(0.0, 1.0)
        notes["T"] = f"T {float(theta.min()):.3f}-{float(theta.max()):.3f} (full at {mid:.2f}±{span:.3f})"
        r_c = 0.92 - 0.72 * below
        g_c = 0.92 - 0.55 * below - 0.62 * above
        b_c = 0.95 - 0.60 * above
        strength = 0.80
        keep = 1.0 - strength
        image[0] = (image[0] * keep + r_c * strength).clamp(0, 1)
        image[1] = (image[1] * keep + g_c * strength).clamp(0, 1)
        image[2] = (image[2] * keep + b_c * strength).clamp(0, 1)

    if conducts:
        k, K, fx, fy, k_ref = scaled_conductance(
            g, theta,
            leak_gain=float(sim.get("leak_gain", 1.0)),
            g_max=float(sim.get("g_max", 1.0)),
            theta_min=float(sim.get("theta_min", 0.0)),
        )
        # Heat map of the cell's total coupling on a fixed 0..max scale (comparable across frames).
        level = (K / k_ref).clamp(0.0, 1.0)
        notes["C"] = f"C Σ g/(1+leak·θ) {float(K.min()):.2f}-{float(K.max()):.2f} (scale 0-{k_ref:.2f})"
        heat = heat_colormap(level)                              # (3,H,W)
        strength = 0.9
        keep = 1.0 - strength
        image[0] = (image[0] * keep + heat[0] * strength).clamp(0, 1)
        image[1] = (image[1] * keep + heat[1] * strength).clamp(0, 1)
        image[2] = (image[2] * keep + heat[2] * strength).clamp(0, 1)
        # Direction as a vector field: net inflow bias (k_left - k_right, k_up - k_down),
        # sampled every few cells, length relative to the frame's strongest bias.
        stride = max(2, H // 16)
        arrows = vector_field_samples(fx, fy, stride=stride)
        notes["C_stride"] = str(stride)

    if modulation:
        span = max(0.02, float(mod.abs().max()))
        strength = (0.9 * mod.abs() / span).clamp(0.0, 1.0)
        notes["H"] = f"H dz {float(mod.min()):+.2f}..{float(mod.max()):+.2f} (full at {span:.2f})"
        closing = (mod < 0).to(mod.dtype)
        r_c = closing * 1.00 + (1 - closing) * 0.25
        g_c = closing * 0.55 + (1 - closing) * 0.55
        b_c = closing * 0.15 + (1 - closing) * 1.00
        keep = 1.0 - strength
        image[0] = (image[0] * keep + r_c * strength).clamp(0, 1)
        image[1] = (image[1] * keep + g_c * strength).clamp(0, 1)
        image[2] = (image[2] * keep + b_c * strength).clamp(0, 1)

    if waves:
        uu = u.clamp(0, 1)
        ub = u_b.clamp(0, 1)
        for c in range(3):
            image[c] = (image[c] + WAVE_A[c] * uu).clamp(0, 1)
        for c in range(3):
            image[c] = (image[c] + WAVE_B[c] * ub).clamp(0, 1)

    if port_glow:
        ports = [(tuple(sim["port_position"]), P_GLOW)]
        if sim.get("sink_position") is not None:
            ports.append((tuple(sim["sink_position"]), S_GLOW))
        uu = u.clamp(0, 1)
        for (py, px), col in ports:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = (py + dy) % H, (px + dx) % H
                    v = uu[yy, xx]
                    for c in range(3):
                        image[c, yy, xx] = (image[c, yy, xx] * (1.0 - v) + col[c] * v).clamp(0, 1)

    rgba = (image.numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8)
    return rgba, arrows, notes
