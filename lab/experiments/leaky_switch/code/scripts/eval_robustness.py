#!/usr/bin/env python3
"""Test-time noise, conductance dropout, and mid-run damage on a WaveguideRouter.

The checkpoint was not trained for these perturbations (noise-free training). Scores measure
out-of-distribution robustness / self-repair, in the spirit of Variengien et al. 2021.

    python3 scripts/eval_robustness.py data/route_7fae_gen250_0.9922_cov0.250.pt
    python3 scripts/eval_robustness.py CKPT --n 256 --seed 777 --json data/eval_7fae_robust.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Callable, Dict, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch

from excitable_ca.routing import routing_model_from_blob, sample_routing_batch

CKPT_DEFAULT = os.path.join(ROOT, "data", "route_7fae_gen250_0.9922_cov0.250.pt")


def wilson(k: int, n: int, z: float = 1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def circle_mask(H: int, W: int, cy: int, cx: int, radius: int, device) -> torch.Tensor:
    ys = torch.arange(H, device=device).view(H, 1)
    xs = torch.arange(W, device=device).view(1, W)
    dy = torch.minimum((ys - cy).abs() % H, H - (ys - cy).abs() % H)
    dx = torch.minimum((xs - cx).abs() % W, W - (xs - cx).abs() % W)
    return ((dy.float() ** 2 + dx.float() ** 2) <= float(radius) ** 2).float()


@torch.no_grad()
def score_episodes(model, bits, targets, pos, ports, grid_size, batch_size) -> Dict[str, object]:
    ok, peak_on, peak_off = [], [], []
    for s in range(0, bits.shape[0], batch_size):
        e = min(bits.shape[0], s + batch_size)
        out = model(bits[s:e], pos[s:e], port_positions=ports[s:e], grid_size=grid_size)
        tgt = targets[s:e]
        ok.append((out["active"] == tgt).all(dim=1).cpu())
        fire = tgt > 0.5
        peak_on.append(out["hard_peak"][fire].cpu())
        peak_off.append(out["hard_peak"][~fire].cpu())
    ok = torch.cat(ok)
    divert = (bits[:, 1] > 0.5).cpu()
    on = torch.cat(peak_on)
    off = torch.cat(peak_off)

    def acc(mask):
        return wilson(int(ok[mask].sum()), int(mask.sum()))

    layouts_ok = ok.view(-1, 2).all(dim=1)
    return {
        "n_episodes": int(ok.numel()),
        "cases": acc(torch.ones_like(ok)),
        "case10": acc(~divert),
        "case11": acc(divert),
        "layouts_solved": wilson(int(layouts_ok.sum()), int(layouts_ok.numel())),
        "peak_on_median": float(on.median()) if on.numel() else None,
        "peak_off_p95": float(off.quantile(0.95)) if off.numel() else None,
    }


def install_tick(
    model,
    *,
    u_noise: float = 0.0,
    g_noise: float = 0.0,
    g_dropout: float = 0.0,
    damage_tick: Optional[int] = None,
    damage_radius: int = 8,
    damage_on_path: bool = True,
    gen: Optional[torch.Generator] = None,
    inplace_damage: bool = True,
) -> Callable[[], None]:
    """Monkey-patch model._tick / forward for robustness probes. Returns a restore() callable.

    inplace_damage=True (eval default) mutates a_base/th_base so the lesion persists.
    inplace_damage=False (training) uses out-of-place updates so autograd / checkpoint stay valid.
    """
    orig_tick = model._tick
    orig_forward = model.forward
    state = {"t": 0, "drop": None, "path_centers": None, "a_base": None, "th_base": None}

    def make_drop(B, H, W, device):
        if g_dropout <= 0:
            return None
        # Per-episode fixed mask: keep (1-p) of cells conducting normally.
        if gen is not None:
            keep = (torch.rand((B, 1, 1, H, W), device=device, generator=gen) >= g_dropout).float()
        else:
            keep = (torch.rand((B, 1, 1, H, W), device=device) >= g_dropout).float()
        return keep

    def tick(h, u, r, pulse, a_base, th_base):
        B, _, H, W = h.shape
        device = h.device
        if state["drop"] is None and g_dropout > 0:
            state["drop"] = make_drop(B, H, W, device)
        if state["a_base"] is not None:
            a_base = state["a_base"]
            th_base = state["th_base"]

        # Optional mid-run lesion: wipe local potential, run-CA state, and baseline wires.
        if damage_tick is not None and state["t"] == int(damage_tick):
            # Per-batch masks so every episode is hit on its A→P corridor (or sheet center).
            masks = []
            for bi in range(B):
                if damage_on_path and state["path_centers"] is not None:
                    cy, cx = state["path_centers"][bi]
                else:
                    cy, cx = H // 2, W // 2
                masks.append(circle_mask(H, W, int(cy), int(cx), damage_radius, device))
            m = torch.stack(masks, dim=0)  # (B, H, W)
            m4 = m.view(B, 1, 1, H, W)
            m1 = m.view(B, 1, H, W)
            keep1, keep4 = (1.0 - m1), (1.0 - m4)
            if inplace_damage:
                # In-place so lesions persist across ticks (a_base/th_base are shared tensors).
                u.mul_(keep1)
                h.mul_(keep1)
                a_base.mul_(keep4).add_(model.default_logit * m4)
                th_base.mul_(keep1).add_(model.default_theta_logit * m1)
            else:
                u = u * keep1
                h = h * keep1
                a_base = a_base * keep4 + model.default_logit * m4
                th_base = th_base * keep1 + model.default_theta_logit * m1
                state["a_base"] = a_base
                state["th_base"] = th_base
            state["last_mask"] = m

        _, g_a, theta_a = model.field(h, a_base, th_base)
        if state["drop"] is not None:
            g_a = g_a * state["drop"]
        if g_noise > 0:
            eps = torch.randn(g_a.shape, device=device, generator=gen) if gen is not None else torch.randn_like(g_a)
            g_a = (g_a * (1.0 + g_noise * eps)).clamp(0.0, model.g_max)

        n_ch = u.shape[1]
        g = torch.cat([g_a, g_a.new_full((B, n_ch - 1, 4, H, W), model.default_g)], dim=1)
        th = torch.cat([theta_a, theta_a.new_full((B, n_ch - 1, H, W), model.default_theta)], dim=1)
        u_next, r_next, drive = model.media.step_input_with_drive(u, r, g, th, pulse=pulse)
        if u_noise > 0:
            eps = torch.randn(u_next.shape, device=device, generator=gen) if gen is not None else torch.randn_like(u_next)
            u_next = (u_next + u_noise * eps).clamp(0.0, 1.0)
        h_next = model.ca(h, u_next, stochastic_mask=False)
        state["t"] += 1
        return h_next, u_next, r_next, drive[:, :1]

    def forward(bits, positions, **kw):
        state["t"] = 0
        state["drop"] = None
        state["last_mask"] = None
        # Torus midpoint between A and P for path-targeted lesions.
        ports = kw.get("port_positions")
        if ports is not None and damage_on_path:
            device = positions.device
            a = positions[:, 0]
            p = ports[:, 0].to(device)
            H = int(kw.get("grid_size", 64)) if isinstance(kw.get("grid_size", 64), int) else int(kw["grid_size"][0])
            W = H if isinstance(kw.get("grid_size", 64), int) else int(kw["grid_size"][1])
            # Shortest-torus midpoint A → P.
            dy = (p[:, 0] - a[:, 0]) % H
            dx = (p[:, 1] - a[:, 1]) % W
            dy = torch.where(dy > H // 2, dy - H, dy)
            dx = torch.where(dx > W // 2, dx - W, dx)
            cy = (a[:, 0] + (dy / 2).round().long()) % H
            cx = (a[:, 1] + (dx / 2).round().long()) % W
            state["path_centers"] = list(zip(cy.tolist(), cx.tolist()))
        else:
            state["path_centers"] = None
        return orig_forward(bits, positions, **kw)

    model._tick = tick  # type: ignore[method-assign]
    model.forward = forward  # type: ignore[method-assign]

    def restore():
        model._tick = orig_tick  # type: ignore[method-assign]
        model.forward = orig_forward  # type: ignore[method-assign]

    return restore


def fmt(rep: Dict) -> str:
    c = rep["cases"]
    return (
        f"cases={c[0]:.3f} [{c[1]:.3f},{c[2]:.3f}]  "
        f"10={rep['case10'][0]:.3f} 11={rep['case11'][0]:.3f}  "
        f"layouts={rep['layouts_solved'][0]:.3f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=CKPT_DEFAULT)
    ap.add_argument("--n", type=int, default=256, help="Episodes (divisible by 2)")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grid", type=int, default=64)
    ap.add_argument("--json", type=str, default=os.path.join(ROOT, "data", "eval_7fae_robust.json"))
    ap.add_argument("--quick", action="store_true", help="Fewer conditions for a smoke test")
    args = ap.parse_args()

    device = pick_device()
    blob = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = routing_model_from_blob(blob, device=device)
    model.eval()

    bits, targets, pos, ports = sample_routing_batch(
        args.n, args.grid, seed=args.seed, device=device, layout="random",
        route_steps=model.route_steps, cases="active",
    )

    results: Dict[str, object] = {
        "ckpt": os.path.basename(args.ckpt),
        "n": args.n,
        "seed": args.seed,
        "note": "Test-time only; model trained noise-free.",
        "conditions": {},
    }

    conditions = [("baseline", dict())]
    if args.quick:
        conditions += [
            ("u_noise_0.01", dict(u_noise=0.01)),
            ("g_dropout_0.25", dict(g_dropout=0.25)),
            ("damage_r8_t32", dict(damage_tick=32, damage_radius=8)),
        ]
    else:
        conditions += [
            ("u_noise_0.005", dict(u_noise=0.005)),
            ("u_noise_0.01", dict(u_noise=0.01)),
            ("u_noise_0.02", dict(u_noise=0.02)),
            ("u_noise_0.05", dict(u_noise=0.05)),
            ("g_noise_0.05", dict(g_noise=0.05)),
            ("g_noise_0.10", dict(g_noise=0.10)),
            ("g_noise_0.20", dict(g_noise=0.20)),
            ("g_dropout_0.05", dict(g_dropout=0.05)),
            ("g_dropout_0.10", dict(g_dropout=0.10)),
            ("g_dropout_0.25", dict(g_dropout=0.25)),
            ("g_dropout_0.50", dict(g_dropout=0.50)),
            ("damage_r6_t32", dict(damage_tick=32, damage_radius=6)),
            ("damage_r8_t32", dict(damage_tick=32, damage_radius=8)),
            ("damage_r12_t32", dict(damage_tick=32, damage_radius=12)),
            ("damage_r8_t16", dict(damage_tick=16, damage_radius=8)),
            ("damage_r8_t48", dict(damage_tick=48, damage_radius=8)),
        ]

    for name, kw in conditions:
        torch.manual_seed(args.seed + (abs(hash(name)) % 10007))
        restore = install_tick(model, gen=None, **kw)
        try:
            rep = score_episodes(model, bits, targets, pos, ports, args.grid, args.batch_size)
        finally:
            restore()
        results["conditions"][name] = rep
        print(f"{name:20s}  {fmt(rep)}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".", exist_ok=True)
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
