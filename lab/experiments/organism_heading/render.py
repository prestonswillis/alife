"""Generation-independent rendering: fields in, RGBA out. Backends hand over plain 2-D arrays."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

BG = np.array([0.05, 0.065, 0.095], dtype=np.float32)
WAVE_A = np.array([0.20, 0.83, 0.60], dtype=np.float32)   # emerald
WAVE_B = np.array([0.71, 0.74, 0.78], dtype=np.float32)   # silver
GLOW_P = np.array([0.98, 0.44, 0.52], dtype=np.float32)
GLOW_S = np.array([0.75, 0.52, 0.99], dtype=np.float32)


def _np(x) -> Optional[np.ndarray]:
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def heat(level: np.ndarray) -> np.ndarray:
    """0..1 -> dark blue, teal, yellow (H, W, 3)."""
    t = np.clip(level, 0, 1)[..., None]
    lo = np.array([0.06, 0.10, 0.22], dtype=np.float32)
    mid = np.array([0.10, 0.55, 0.60], dtype=np.float32)
    hi = np.array([0.98, 0.86, 0.35], dtype=np.float32)
    return np.where(t < 0.5, lo + (mid - lo) * (t * 2), mid + (hi - mid) * ((t - 0.5) * 2))


def compose(
    *,
    a: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    extra: Sequence[Tuple[np.ndarray, np.ndarray]] = (),
    underlay: Optional[np.ndarray] = None,
    underlay_strength: float = 0.85,
    glows: Sequence[Tuple[Tuple[int, int], np.ndarray, float]] = (),
    shape: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Background, an optional 0..1 heat underlay (conductance, threshold, ...), then additive waves.
    extra: more (field, colour) pairs added like waves. glows: (pos, colour, level) 3x3 port glows."""
    a, b, underlay = _np(a), _np(b), _np(underlay)
    ref = next((x for x in (a, b, underlay) if x is not None), None)
    H, W = ref.shape if ref is not None else shape
    img = np.broadcast_to(BG, (H, W, 3)).copy()
    if underlay is not None:
        img = img * (1 - underlay_strength) + heat(underlay) * underlay_strength
    for field, col in [(a, WAVE_A), (b, WAVE_B), *[(_np(f), np.asarray(c, dtype=np.float32)) for f, c in extra]]:
        if field is not None:
            img = img + np.clip(field, 0, 1)[..., None] * col
    img = np.clip(img, 0, 1)
    for (py, px), col, level in glows:
        v = float(np.clip(level, 0, 1))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                y, x = (py + dy) % H, (px + dx) % W
                img[y, x] = img[y, x] * (1 - v) + col * v
    rgba = np.empty((H, W, 4), dtype=np.uint8)
    rgba[..., :3] = (img * 255).astype(np.uint8)
    rgba[..., 3] = 255
    return rgba


def window_peak(field: np.ndarray, pos: Tuple[int, int]) -> float:
    """Max over the 3x3 torus window at pos (the ports' readout window)."""
    H, W = field.shape
    y, x = pos
    return float(max(field[(y + dy) % H, (x + dx) % W] for dy in (-1, 0, 1) for dx in (-1, 0, 1)))


def normalize(x: np.ndarray, lo: Optional[float] = None, hi: Optional[float] = None) -> np.ndarray:
    lo = float(np.min(x)) if lo is None else lo
    hi = float(np.max(x)) if hi is None else hi
    return np.clip((x - lo) / max(1e-6, hi - lo), 0, 1)


LAYERS: Dict[str, Dict[str, str]] = {
    "waves": {"label": "Q", "title": "Waves: A's (green) and B's (silver) excitation"},
    "port_glow": {"label": "W", "title": "Port glow at the outputs"},
    "conducts": {"label": "C", "title": "Conductance: the learned wires (heat map)"},
    "threshold": {"label": "T", "title": "Threshold / damping field (heat map)"},
}
