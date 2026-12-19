#!/usr/bin/env python3
"""A's potential at the last run tick on the first layouts of the evaluation seed, plus the first error.

    python3 paper/brief/make_layouts_figure.py

Layouts are taken in order with no screening. Writes fig_layouts.pdf.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from make_run_figure import CKPT, SEED, VMAX_U, mark  # noqa: E402
GRID = int(os.environ.get("SWITCH_GRID", "96"))
from excitable_ca.routing import routing_model_from_blob, sample_routing_batch  # noqa: E402

N_SHOWN = 6
N_EPISODES = 1024
BATCH = 16


@torch.no_grad()
def main():
    torch.manual_seed(0)
    model = routing_model_from_blob(torch.load(CKPT, map_location="cpu", weights_only=False), device="cpu").eval()
    thr = model.event_threshold
    bits, targets, pos, ports = sample_routing_batch(N_EPISODES, GRID, seed=SEED, device="cpu", layout="random",
                                                     route_steps=model.route_steps, cases="active")
    shown, error = [], None
    for s in range(0, N_EPISODES, BATCH):
        sl = slice(s, s + BATCH)
        out = model(bits[sl], pos[sl], port_positions=ports[sl], grid_size=GRID)
        ok = ((out["hard_peak"] >= thr).float() == targets[sl]).all(dim=1).view(-1, 2)
        for i in range(ok.shape[0]):
            layout = (s // 2) + i
            item = (layout, out["u_trace"][2 * i:2 * i + 2, -1, 0], out["hard_peak"][2 * i:2 * i + 2], bool(ok[i].all()))
            if len(shown) < N_SHOWN:
                shown.append(item)
            elif error is None and not item[3]:
                error = item
        if len(shown) == N_SHOWN and error is not None:
            break
    print("shown layouts:", [(l, c) for l, _, _, c in shown])
    if error is not None:
        print(f"first error: layout {error[0]}  peaks (P, S) case 10 {error[2][0].tolist()}  case 11 {error[2][1].tolist()}")
    cols = shown + ([error] if error is not None else [])

    fig, axes = plt.subplots(2, len(cols), figsize=(7.0, 2.45), gridspec_kw={"wspace": 0.06, "hspace": 0.08})
    for j, (layout, u_end, peaks, correct) in enumerate(cols):
        e0 = 2 * layout
        for case in (0, 1):
            ax = axes[case, j]
            im = ax.imshow(u_end[case].numpy(), cmap="magma", vmin=0, vmax=VMAX_U, interpolation="nearest")
            mark(ax, pos[e0 + case].tolist(), ports[e0 + case].tolist(), bool(bits[e0 + case, 1] > 0.5),
                 (peaks[case] >= thr).tolist())
            ax.set_xticks([])
            ax.set_yticks([])
            p, s_ = peaks[case].tolist()
            ax.set_xlabel(f"P {p:.2f}  S {s_:.2f}", fontsize=6, labelpad=1.5)
        title = f"layout {layout}" if correct else f"layout {layout}: wrong\n(case 11, P also active)"
        axes[0, j].set_title(title, fontsize=7, color="black" if correct else "#c0602a")
        if not correct:
            for ax in axes[:, j]:
                for sp in ax.spines.values():
                    sp.set_edgecolor("#c0602a")
                    sp.set_linewidth(1.5)
    axes[0, 0].set_ylabel("case 10: $A$ on", fontsize=7)
    axes[1, 0].set_ylabel("case 11: $A$, $B$ on", fontsize=7)
    fig.subplots_adjust(left=0.035, right=0.915, top=0.92, bottom=0.06)
    cax = fig.add_axes([0.925, 0.12, 0.011, 0.76])
    fig.colorbar(im, cax=cax, label="$u$ at tick 96 (clipped at 0.6)").ax.tick_params(labelsize=6)
    fig.savefig(os.path.join(HERE, "fig_layouts.pdf"))
    fig.savefig(os.path.join(HERE, "fig_layouts_preview.png"), dpi=170)
    print("wrote fig_layouts.pdf")


if __name__ == "__main__":
    main()
