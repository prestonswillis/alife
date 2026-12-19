#!/usr/bin/env python3
"""Snapshots of the trained model running on one fresh layout, case 10 and case 11.

    python3 paper/brief/make_run_figure.py [--layout K]

Picks the K-th layout of the evaluation seed (777) on which both cases are correct and writes
fig_run.pdf: A's potential at several run ticks for both cases, and A's mean conductance at the start
and end of each run.
"""
import argparse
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

CKPT = os.environ.get("SWITCH_CKPT", os.path.join(ROOT, "data", "route_174a_gen1510_0.9922_cov0.416.pt"))
SEED = 777
TICKS = (24, 48, 96)
VMAX_U = 0.6

plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.titlesize": 7, "pdf.fonttype": 42})


@torch.no_grad()
def run(model, bits, pos, ports, grid):
    """Repeat the model's run loop, keeping both channels' potential and A's mean conductance."""
    a_base, th_base = model._configure(ports, pos, (grid, grid), bits.device, model.warmup_steps)
    pulse = model.encode_inputs(bits, pos, (grid, grid), bits.device)
    B = bits.shape[0]
    h = torch.zeros((B, model.hidden_dim, grid, grid))
    u = torch.zeros((B, pulse.shape[1], grid, grid))
    r = torch.zeros_like(u)
    g0 = model.field(h, a_base, th_base)[1].mean(dim=2)[:, 0]
    us = []
    for _ in range(model.route_steps):
        h, u, r, _ = model._tick(h, u, r, pulse, a_base, th_base)
        us.append(u[:, :2].clone())
    g_end = model.field(h, a_base, th_base)[1].mean(dim=2)[:, 0]
    return torch.stack(us, dim=1), g0, g_end  # (B, T, 2, H, W), (B, H, W), (B, H, W)


FIRE = "#00e5ff"


def mark(ax, pos, ports, b_on, fires=(False, False)):
    """Outline each terminal's 3x3 block (wrapped across the torus edges) and label it inside the panel."""
    H, W = ax.get_images()[0].get_array().shape[:2]
    for (y, x), name, filled, fired in ((ports[0], "P", True, fires[0]), (ports[1], "S", True, fires[1]),
                                        (pos[0], "A", True, False), (pos[1], "B", b_on, False)):
        color = FIRE if fired else ("white" if filled else "#bbbbbb")
        for oy in (-H, 0, H):
            for ox in (-W, 0, W):
                ax.add_patch(plt.Rectangle((x + ox - 1.5, y + oy - 1.5), 3, 3, fill=False, lw=1.2 if fired else 0.8,
                                           ec=color, ls="-" if filled else ":",
                                           path_effects=[pe.withStroke(linewidth=1.8, foreground="black")]))
        left = x > W - 8
        below = y < 7
        ax.text(x - 2.5 if left else x + 2.5, y + 2.5 if below else y - 2.5, name, color=color,
                fontsize=6.5, fontweight="bold", ha="right" if left else "left", va="top" if below else "bottom",
                path_effects=[pe.withStroke(linewidth=1.5, foreground="black")])
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", type=int, default=1)
    ap.add_argument("--grid", type=int, default=64)
    ap.add_argument("--preview", type=str, default=None)
    args = ap.parse_args()
    torch.manual_seed(0)
    model = routing_model_from_blob(torch.load(CKPT, map_location="cpu", weights_only=False), device="cpu").eval()

    bits, targets, pos, ports = sample_routing_batch(64, args.grid, seed=SEED, device="cpu", layout="random",
                                                     route_steps=model.route_steps, cases="active")
    found = -1
    for k in range(0, bits.shape[0], 2):
        sl = slice(k, k + 2)
        out = model(bits[sl], pos[sl], port_positions=ports[sl], grid_size=args.grid)
        if bool((out["active"].float() == targets[sl]).all()):
            found += 1
            if found == args.layout:
                break
    else:
        sys.exit("no such layout")
    sl = slice(k, k + 2)
    us, g0, g_end = run(model, bits[sl], pos[sl], ports[sl], args.grid)
    print(f"layout index {k // 2}: A={pos[k, 0].tolist()} B={pos[k, 1].tolist()} "
          f"P={ports[k, 0].tolist()} S={ports[k, 1].tolist()}  peaks {out['hard_peak'].tolist()}")

    n = len(TICKS)
    fig, grid_axes = plt.subplots(2, n + 3, figsize=(7.0, 3.05),
                                  gridspec_kw={"wspace": 0.06, "hspace": 0.08,
                                               "width_ratios": [1] * n + [0.12, 1, 1]})
    for ax in grid_axes[:, n]:
        ax.set_visible(False)
    axes = np.concatenate([grid_axes[:, :n], grid_axes[:, n + 1:]], axis=1)
    gmax = float(model.g_max)
    fired = (out["hard_peak"] >= model.event_threshold).tolist()
    for case in (0, 1):
        e = k + case
        b_on = bool(bits[e, 1] > 0.5)
        for j, t in enumerate(TICKS):
            ax = axes[case, j]
            im_u = ax.imshow(us[case, t - 1, 0].numpy(), cmap="magma", vmin=0, vmax=VMAX_U, interpolation="nearest")
            fires = fired[case] if t == TICKS[-1] else (False, False)
            mark(ax, pos[e].tolist(), ports[e].tolist(), b_on, fires)
            if case == 0:
                ax.set_title(f"$A$'s potential, tick {t}")
        for j, (g, title) in enumerate(((g0[case], "$A$'s conductance, tick 0"),
                                        (g_end[case], "$A$'s conductance, tick 96"))):
            ax = axes[case, n + j]
            im_g = ax.imshow(g.numpy(), cmap="viridis", vmin=0, vmax=gmax, interpolation="nearest")
            mark(ax, pos[e].tolist(), ports[e].tolist(), b_on)
            if case == 0:
                ax.set_title(title)
        axes[case, 0].set_ylabel(("case 10: $A$ on", "case 11: $A$, $B$ on")[case], fontsize=7)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.subplots_adjust(left=0.035, right=0.995, top=0.93, bottom=0.22)

    def bar_under(im, cols, label):
        x0 = axes[1, cols[0]].get_position().x0
        x1 = axes[1, cols[-1]].get_position().x1
        cax = fig.add_axes([x0 + 0.1 * (x1 - x0), 0.125, 0.8 * (x1 - x0), 0.025])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label(label, fontsize=7, labelpad=1)
        cb.ax.tick_params(labelsize=6)

    bar_under(im_u, range(n), "$A$'s potential $u$ (clipped at 0.6)")
    bar_under(im_g, (n, n + 1), "$A$'s mean conductance $g$")
    fig.savefig(os.path.join(HERE, "fig_run.pdf"))
    fig.savefig(args.preview or os.path.join(HERE, "fig_run_preview.png"), dpi=170)
    print("wrote fig_run.pdf")


if __name__ == "__main__":
    main()
