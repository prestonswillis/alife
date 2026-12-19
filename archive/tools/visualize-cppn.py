"""
visualize-cppn.py — Matplotlib heatmap of a BasicCPPN genome.

Usage:
    python tools/visualize-cppn.py <model.pt> [options]

Options:
    --in-channels   INT   Input channels for conv weight grid  (default: 4)
    --out-channels  INT   Output channels for conv weight grid (default: 32)
    --kernel-size   INT   Kernel size                          (default: 3)
    --layer         STR   Which view: weights | activations | kernels (default: weights)
    --device        STR   cpu or cuda                          (default: cpu)

Produces three figure panels:
  1. CPPN weight matrices (fc1, fc2, fc3 as heatmaps)
  2. CPPN output surface sweeping two input dims (r, in_ch) at fixed out_ch=0
  3. Generated conv1 kernels (first N out-channels, all in-channels)
"""

import sys
import os
import argparse

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm

# ---------------------------------------------------------------------------
# Allow importing BasicCPPN from the project root without installing the pkg.
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from main import BasicCPPN


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_cppn(path: str, device: str) -> BasicCPPN:
    state = torch.load(path, map_location=device, weights_only=True)
    # The state_dict may come from EnergyDistributionCNN; pull out cppn keys.
    cppn_prefix = "cppn."
    cppn_state = {
        k[len(cppn_prefix):]: v
        for k, v in state.items()
        if k.startswith(cppn_prefix)
    }
    if not cppn_state:
        # File may already be a plain CPPN state dict
        cppn_state = state
    cppn = BasicCPPN(device=device, n_outputs=cppn_state["fc3.weight"].shape[0])
    cppn.load_state_dict(cppn_state)
    cppn.eval()
    return cppn


def diverging_norm(data: np.ndarray):
    vmin, vmax = data.min(), data.max()
    if vmin < 0 < vmax:
        return TwoSlopeNorm(vcenter=0, vmin=vmin, vmax=vmax)
    return None


def heatmap(ax, data: np.ndarray, title: str, cmap="RdBu_r"):
    norm = diverging_norm(data)
    im = ax.imshow(data, aspect="auto", cmap=cmap, norm=norm,
                   interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("col", fontsize=7)
    ax.set_ylabel("row", fontsize=7)
    ax.tick_params(labelsize=6)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


# ---------------------------------------------------------------------------
# Panel 1 – raw weight matrices
# ---------------------------------------------------------------------------

def plot_weight_matrices(cppn: BasicCPPN, fig, outer_gs):
    layers = [
        ("fc1.weight",  cppn.fc1.weight.detach().cpu().numpy(),  f"(16×{cppn.fc1.in_features})"),
        ("fc1.bias",    cppn.fc1.bias.detach().cpu().numpy().reshape(1, -1), "(1×16)"),
        ("fc2.weight",  cppn.fc2.weight.detach().cpu().numpy(),  "(16×16)"),
        ("fc2.bias",    cppn.fc2.bias.detach().cpu().numpy().reshape(1, -1), "(1×16)"),
        ("fc3.weight",  cppn.fc3.weight.detach().cpu().numpy(),  f"({cppn.fc3.out_features}×16)"),
        ("fc3.bias",    cppn.fc3.bias.detach().cpu().numpy().reshape(1, -1), f"(1×{cppn.fc3.out_features})"),
    ]
    inner = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer_gs, hspace=0.6, wspace=0.4)
    for idx, (name, mat, shape) in enumerate(layers):
        ax = fig.add_subplot(inner[idx // 3, idx % 3])
        heatmap(ax, mat, f"{name}\n{shape}")


# ---------------------------------------------------------------------------
# Panel 2 – output surface over the cell-local (x, y) plane, in_ch=out_ch=0
# ---------------------------------------------------------------------------

def plot_output_surface(cppn: BasicCPPN, fig, outer_gs, resolution=64):
    xy_vals = np.linspace(-1.5, 1.5, resolution)

    X, Y = np.meshgrid(xy_vals, xy_vals)
    zeros = np.zeros(resolution * resolution)
    coords = np.stack([X.ravel(), Y.ravel(), np.hypot(X, Y).ravel(), zeros, zeros], axis=1)
    coords_t = torch.tensor(coords, dtype=torch.float32, device=cppn.device)
    with torch.no_grad():
        out = cppn(coords_t)[:, 0].cpu().numpy().reshape(resolution, resolution)

    ax = fig.add_subplot(outer_gs)
    norm = diverging_norm(out)
    im = ax.imshow(out, origin="upper", aspect="auto", cmap="RdBu_r", norm=norm,
                   extent=[xy_vals.min(), xy_vals.max(), xy_vals.max(), xy_vals.min()])
    ax.set_title("CPPN output surface, head 0\n(local x vs y, in_ch=out_ch=0)", fontsize=8)
    ax.set_xlabel("x (right)", fontsize=7)
    ax.set_ylabel("y (down)", fontsize=7)
    ax.tick_params(labelsize=6)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


# ---------------------------------------------------------------------------
# Panel 3 – generated conv kernels
# ---------------------------------------------------------------------------

def plot_kernels(cppn: BasicCPPN, fig, outer_gs,
                 in_channels: int, out_channels: int, kernel_size: int,
                 max_out: int = 8):
    with torch.no_grad():
        kernels = cppn.generate_conv_weights(in_channels, out_channels, kernel_size)
    kernels = kernels.detach().cpu().numpy()          # (out_ch, in_ch, ky, kx)

    n_out = min(out_channels, max_out)
    inner = gridspec.GridSpecFromSubplotSpec(
        n_out, in_channels, subplot_spec=outer_gs,
        hspace=0.05, wspace=0.05
    )

    vabs = np.abs(kernels[:n_out]).max() or 1.0
    norm = TwoSlopeNorm(vcenter=0, vmin=-vabs, vmax=vabs) if vabs > 0 else None

    for o in range(n_out):
        for i in range(in_channels):
            ax = fig.add_subplot(inner[o, i])
            ax.imshow(kernels[o, i], cmap="RdBu_r", norm=norm,
                      interpolation="nearest", aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_ylabel(f"o{o}", fontsize=6, rotation=0, labelpad=12)
            if o == 0:
                ax.set_title(f"i{i}", fontsize=6)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Visualise a BasicCPPN genome")
    parser.add_argument("model", help="Path to .pt file")
    parser.add_argument("--in-channels",  type=int, default=4)
    parser.add_argument("--out-channels", type=int, default=32)
    parser.add_argument("--kernel-size",  type=int, default=3)
    parser.add_argument("--device",       default="cpu")
    parser.add_argument("--out",          default=None,
                        help="Save figure to this path instead of showing it")
    args = parser.parse_args()

    cppn = load_cppn(args.model, args.device)

    fig = plt.figure(figsize=(18, 14))
    fig.suptitle(f"CPPN genome — {os.path.basename(args.model)}", fontsize=11)

    outer = gridspec.GridSpec(3, 1, figure=fig,
                              height_ratios=[1.0, 0.9, 1.4],
                              hspace=0.55)

    # Panel 1: weight matrices
    plot_weight_matrices(cppn, fig, outer[0])

    # Panel 2: output surface
    plot_output_surface(cppn, fig, outer[1])

    # Panel 3: generated kernels
    plot_kernels(cppn, fig, outer[2],
                 in_channels=args.in_channels,
                 out_channels=args.out_channels,
                 kernel_size=args.kernel_size)

    if args.out:
        fig.savefig(args.out, dpi=150, bbox_inches="tight")
        print(f"Saved to {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
