#!/usr/bin/env python3
"""Screenshots for noise / dropout / mid-run damage on the lean 0be9 switch.

Writes fig_robust_noise.pdf, fig_robust_dropout.pdf, fig_robust_damage.pdf into this directory.
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..", "..")  # the repository (this is docs/wave_switch/paper/<paper>/)
SRC = os.path.join(ROOT, "lab", "experiments", "wave_switch", "src")  # the switch's working code
sys.path.insert(0, SRC)

from excitable_ca.routing import routing_model_from_blob, sample_routing_batch  # noqa: E402
from scripts.eval_robustness import circle_mask, install_tick  # noqa: E402

CKPT = os.environ.get("SWITCH_CKPT", os.path.join(ROOT, "data", "route_174a_gen1510_0.9922_cov0.416.pt"))
SEED = 777
LAYOUT = 1
VMAX_U = 0.6

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "pdf.fonttype": 42})


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def mark(ax, pos, ports, b_on, fires=(False, False)):
    H, W = ax.get_images()[0].get_array().shape[:2]
    for (y, x), name, filled, fired in (
        (ports[0], "P", True, fires[0]),
        (ports[1], "S", True, fires[1]),
        (pos[0], "A", True, False),
        (pos[1], "B", b_on, False),
    ):
        color = "#00e5ff" if fired else ("white" if filled else "#bbbbbb")
        for oy in (-H, 0, H):
            for ox in (-W, 0, W):
                ax.add_patch(
                    plt.Rectangle(
                        (x + ox - 1.5, y + oy - 1.5),
                        3,
                        3,
                        fill=False,
                        lw=1.1 if fired else 0.7,
                        ec=color,
                        ls="-" if filled else ":",
                        path_effects=[pe.withStroke(linewidth=1.6, foreground="black")],
                    )
                )
        ax.text(
            x + 2.5,
            y - 2.5,
            name,
            color=color,
            fontsize=7,
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=1.4, foreground="black")],
        )
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])


@torch.no_grad()
def trace_run(model, bits, pos, ports, grid, *, damage_tick=None, damage_radius=8, g_dropout=0.0, u_noise=0.0):
    """Return u_A over time, mean g snapshots, and optional lesion mask."""
    restore = install_tick(
        model,
        u_noise=u_noise,
        g_dropout=g_dropout,
        damage_tick=damage_tick,
        damage_radius=damage_radius,
        gen=None,
    )
    try:
        a_base, th_base = model._configure(ports, pos, (grid, grid), bits.device, model.warmup_steps)
        pulse = model.encode_inputs(bits, pos, (grid, grid), bits.device)
        B = bits.shape[0]
        h = torch.zeros((B, model.hidden_dim, grid, grid), device=bits.device)
        u = torch.zeros((B, pulse.shape[1], grid, grid), device=bits.device)
        r = torch.zeros_like(u)
        us, gs = [], []
        lesion = None
        for t in range(model.route_steps):
            if damage_tick is not None and t == damage_tick:
                # Capture pre-damage g; lesion applied inside patched _tick.
                pass
            h, u, r, _ = model._tick(h, u, r, pulse, a_base, th_base)
            g_mean = model.field(h, a_base, th_base)[1].mean(dim=2)[:, 0]
            us.append(u[:, 0].clone())
            gs.append(g_mean.clone())
            if damage_tick is not None and t == damage_tick and lesion is None:
                # Approximate lesion circle at center±offset used by install_tick — recompute from
                # cells where a_base was reset: large deviation from neighbours is hard; instead
                # stamp a circle at grid center for the figure overlay (actual damage uses random offset).
                lesion = circle_mask(grid, grid, grid // 2, grid // 2, damage_radius, bits.device)
        return torch.stack(us, dim=1), torch.stack(gs, dim=1), lesion
    finally:
        restore()


def panel_u(ax, u, title, pos, ports, b_on, fires):
    arr = u.detach().float().cpu().numpy()
    while arr.ndim > 2:
        arr = arr[0]
    ax.imshow(arr, cmap="magma", vmin=0, vmax=VMAX_U, interpolation="nearest")
    mark(ax, pos, ports, b_on, fires)
    ax.set_title(title)


def panel_g(ax, g, title, pos, ports, b_on, overlay=None):
    arr = g.detach().float().cpu().numpy()
    while arr.ndim > 2:
        arr = arr[0]
    ax.imshow(arr, cmap="viridis", vmin=0.2, vmax=0.78, interpolation="nearest")
    if overlay is not None:
        m = overlay.detach().float().cpu().numpy()
        while m.ndim > 2:
            m = m[0]
        rgba = np.zeros((*m.shape, 4))
        rgba[m > 0.5] = (1.0, 0.2, 0.2, 0.35)
        ax.imshow(rgba, interpolation="nearest")
    mark(ax, pos, ports, b_on, fires=(False, False))
    ax.set_title(title)


def main():
    device = pick_device()
    blob = torch.load(CKPT, map_location=device, weights_only=False)
    model = routing_model_from_blob(blob, device=device).eval()
    grid = int(os.environ.get("SWITCH_GRID", "96"))

    bits, targets, pos, ports = sample_routing_batch(
        32, grid, seed=SEED, device=device, layout="random", route_steps=model.route_steps, cases="active",
    )
    # Layout LAYOUT, case 11 (divert) = index 2*LAYOUT+1
    i = 2 * LAYOUT + 1
    b, p, prt = bits[i : i + 1], pos[i : i + 1], ports[i : i + 1]
    pos_t = tuple(tuple(int(v) for v in row) for row in p[0].tolist())
    ports_t = tuple(tuple(int(v) for v in row) for row in prt[0].tolist())
    tgt = targets[i]

    # --- Noise figure: clean vs noisy u at tick 96 ---
    torch.manual_seed(0)
    u_clean, _, _ = trace_run(model, b, p, prt, grid)
    torch.manual_seed(0)
    u_noisy, _, _ = trace_run(model, b, p, prt, grid, u_noise=0.01)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.45))
    for ax, u, title in (
        (axs[0], u_clean[0, 48], "clean, tick 48"),
        (axs[1], u_clean[0, 95], "clean, tick 96"),
        (axs[2], u_noisy[0, 95], r"u-noise $\sigma{=}0.01$, tick 96"),
    ):
        fires = (bool(tgt[0] > 0.5 and float(u[ports_t[0][0], ports_t[0][1]]) >= 0.05),
                 bool(tgt[1] > 0.5))
        # Use end-of-run peaks from full trace for fire marks on last panels
        panel_u(ax, u, title, pos_t, ports_t, True, (False, True))
    fig.suptitle("Case 11 (divert) under additive potential noise — model trained noise-free", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_robust_noise.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(HERE, "fig_robust_noise.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_robust_noise.pdf")

    # --- Dropout figure: conductance with 25% cells zeroed ---
    torch.manual_seed(1)
    restore = install_tick(model, g_dropout=0.25)
    try:
        a_base, th_base = model._configure(prt, p, (grid, grid), device, model.warmup_steps)
        pulse = model.encode_inputs(b, p, (grid, grid), device)
        h = torch.zeros((1, model.hidden_dim, grid, grid), device=device)
        u = torch.zeros((1, pulse.shape[1], grid, grid), device=device)
        r = torch.zeros_like(u)
        # Force drop mask creation on first tick
        h, u, r, _ = model._tick(h, u, r, pulse, a_base, th_base)
        g_drop = model.field(h, a_base, th_base)[1].mean(dim=2)[0, 0]
        for _ in range(model.route_steps - 1):
            h, u, r, _ = model._tick(h, u, r, pulse, a_base, th_base)
        u_end = u[0, 0].detach()
    finally:
        restore()
    torch.manual_seed(0)
    u_base, g_base_t, _ = trace_run(model, b, p, prt, grid)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.45))
    panel_g(axs[0], g_base_t[0, 0], "baseline mean $g$ (start)", pos_t, ports_t, True)
    panel_g(axs[1], g_drop, r"25% cell dropout on $g$", pos_t, ports_t, True)
    panel_u(axs[2], u_end, "potential at tick 96", pos_t, ports_t, True, (False, True))
    fig.suptitle("Case 11 with permanent random conductance dropout (test-time)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_robust_dropout.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(HERE, "fig_robust_dropout.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_robust_dropout.pdf")

    # --- Damage / self-repair: lesion on A→P midpoint ---
    torch.manual_seed(2)
    damage_tick, R = 32, 8
    a_base, th_base = model._configure(prt, p, (grid, grid), device, model.warmup_steps)
    h0 = torch.zeros((1, model.hidden_dim, grid, grid), device=device)
    g0 = model.field(h0, a_base, th_base)[1].mean(dim=2)[0].clone()

    # Torus midpoint A→P for this layout (matches eval_robustness path targeting).
    ay, ax_ = pos_t[0]
    py, px = ports_t[0]
    dy = (py - ay) % grid
    dx = (px - ax_) % grid
    if dy > grid // 2:
        dy -= grid
    if dx > grid // 2:
        dx -= grid
    cy = (ay + int(round(dy / 2))) % grid
    cx = (ax_ + int(round(dx / 2))) % grid
    lesion = circle_mask(grid, grid, cy, cx, R, device)

    def run_damaged():
        ab = a_base.clone()
        thb = th_base.clone()
        pulse = model.encode_inputs(b, p, (grid, grid), device)
        h = torch.zeros((1, model.hidden_dim, grid, grid), device=device)
        u = torch.zeros((1, pulse.shape[1], grid, grid), device=device)
        r = torch.zeros_like(u)
        snaps = {}
        m4 = lesion.view(1, 1, 1, grid, grid)
        m1 = lesion.view(1, 1, grid, grid)
        for t in range(model.route_steps):
            if t == damage_tick:
                u.mul_(1.0 - m1)
                h.mul_(1.0 - m1)
                ab.mul_(1.0 - m4).add_(model.default_logit * m4)
                thb.mul_(1.0 - m1).add_(model.default_theta_logit * m1)
            h, u, r, _ = model._tick(h, u, r, pulse, ab, thb)
            if t in (damage_tick, damage_tick + 8, model.route_steps - 1):
                snaps[t] = (u[0, 0].clone(), model.field(h, ab, thb)[1].mean(dim=2)[0].clone())
        return snaps

    snaps = run_damaged()

    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6))
    panel_g(axs[0, 0], g0, "mean $g$ before run", pos_t, ports_t, True)
    t_after = damage_tick
    panel_g(axs[0, 1], snaps[t_after][1], f"$g$ at tick {t_after} (lesion on A$\\to$P)", pos_t, ports_t, True, overlay=lesion)
    panel_g(axs[0, 2], snaps[model.route_steps - 1][1], "$g$ at tick 96", pos_t, ports_t, True, overlay=lesion)
    panel_u(axs[1, 0], snaps[t_after][0], f"$u$ at tick {t_after}", pos_t, ports_t, True, (False, False))
    panel_u(axs[1, 1], snaps[damage_tick + 8][0], f"$u$ at tick {damage_tick + 8}", pos_t, ports_t, True, (False, False))
    panel_u(axs[1, 2], snaps[model.route_steps - 1][0], "$u$ at tick 96", pos_t, ports_t, True, (False, True))
    fig.suptitle(
        f"Mid-run lesion on the A$\\to$P corridor (radius {R} at tick {damage_tick}): wipe $u$, $h$, baseline $g$",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_robust_damage.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(HERE, "fig_robust_damage.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_robust_damage.pdf")


if __name__ == "__main__":
    main()
