import os

import matplotlib.pyplot as plt
import numpy as np

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "results", "figures")
DPI = 300

PAIR_NAMES = [
    ("a", "b", 0, 1),
    ("a", "c", 0, 2),
    ("a", "d", 0, 3),
    ("b", "c", 1, 2),
    ("b", "d", 1, 3),
    ("c", "d", 2, 3),
]


def _ensure_dir():
    os.makedirs(FIGURES_DIR, exist_ok=True)


def figure1_delta_r_vs_g(gradient_results):
    _ensure_dir()
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.ravel()
    for ax, entry in zip(axes, gradient_results):
        G_vals = [p["G"] for p in entry["g_curve"]]
        delta_rs = [p["delta_r"] for p in entry["g_curve"]]
        ax.plot(G_vals, delta_rs, "o-", markersize=3)
        theta = entry["theta"]
        ax.set_title(f"θ=({theta[0]:.2f},{theta[1]:.2f},{theta[2]:.2f},{theta[3]:.2f})")
        ax.axhline(0.05, color="r", linestyle="--", linewidth=0.8)
        ax.set_xlabel("G")
        ax.set_ylabel("ΔR")
    for ax in axes[len(gradient_results) :]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig1_delta_r_vs_g.png"), dpi=DPI)
    plt.close(fig)


def figure2_histogram_delta_r(sweep_results):
    _ensure_dir()
    delta_rs = [r["delta_r"] for r in sweep_results]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(delta_rs, bins=50, edgecolor="black", linewidth=0.3)
    ax.axvline(0.05, color="r", linestyle="--", label="τ=0.05")
    ax.set_xlabel("ΔR")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of ΔR across parameter sweep")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig2_delta_r_histogram.png"), dpi=DPI)
    plt.close(fig)


def figure3_pairwise_heatmaps(sweep_results):
    _ensure_dir()
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    delta_rs = np.array([r["delta_r"] for r in sweep_results])
    thetas = np.array([r["theta"] for r in sweep_results])
    for ax, (name1, name2, i, j) in zip(axes, PAIR_NAMES):
        xi = thetas[:, i]
        xj = thetas[:, j]
        grid_n = 40
        xi_edges = np.linspace(-2, 2, grid_n + 1)
        xj_edges = np.linspace(-2, 2, grid_n + 1)
        heat = np.full((grid_n, grid_n), np.nan)
        for gi in range(grid_n):
            for gj in range(grid_n):
                mask = (
                    (xi >= xi_edges[gi])
                    & (xi < xi_edges[gi + 1])
                    & (xj >= xj_edges[gj])
                    & (xj < xj_edges[gj + 1])
                )
                if mask.any():
                    heat[gi, gj] = np.max(delta_rs[mask])
        im = ax.imshow(
            heat.T,
            origin="lower",
            extent=[-2, 2, -2, 2],
            aspect="auto",
            cmap="viridis",
        )
        ax.set_xlabel(name1)
        ax.set_ylabel(name2)
        ax.set_title(f"max ΔR: ({name1},{name2})")
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig3_pairwise_heatmaps.png"), dpi=DPI)
    plt.close(fig)


def figure4_spatial_u_bar(sweep_results, top_n=5):
    _ensure_dir()
    sorted_results = sorted(sweep_results, key=lambda r: r["delta_r"], reverse=True)
    top = sorted_results[:top_n]
    fig, axes = plt.subplots(top_n, 2, figsize=(8, 3 * top_n))
    if top_n == 1:
        axes = np.array([axes])
    for row, entry in enumerate(top):
        u_driven = entry["u_bar_driven"]
        u_control = entry["u_bar_control"]
        theta = entry["theta"]
        im0 = axes[row, 0].imshow(u_control, origin="lower", cmap="coolwarm")
        axes[row, 0].set_title(f"G=0  θ=({theta[0]:.2f},{theta[1]:.2f})")
        im1 = axes[row, 1].imshow(u_driven, origin="lower", cmap="coolwarm")
        axes[row, 1].set_title(f"G=1  ΔR={entry['delta_r']:.3f}")
        fig.colorbar(im0, ax=axes[row, 0], fraction=0.046)
        fig.colorbar(im1, ax=axes[row, 1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig4_spatial_u_bar.png"), dpi=DPI)
    plt.close(fig)


def figure5_lambda_vs_te(sweep_results):
    _ensure_dir()
    te = [r["driven"]["TE"] for r in sweep_results]
    lam = [r["driven"]["lambda"] for r in sweep_results]
    delta_rs = [r["delta_r"] for r in sweep_results]
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(te, lam, c=delta_rs, cmap="plasma", s=8, alpha=0.6)
    ax.set_xlabel("TE (driven)")
    ax.set_ylabel("λ (driven)")
    ax.set_title("λ vs TE colored by ΔR")
    fig.colorbar(sc, ax=ax, label="ΔR")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig5_lambda_vs_te.png"), dpi=DPI)
    plt.close(fig)


def generate_all_figures(sweep_results, gradient_results):
    figure1_delta_r_vs_g(gradient_results)
    figure2_histogram_delta_r(sweep_results)
    figure3_pairwise_heatmaps(sweep_results)
    figure4_spatial_u_bar(sweep_results)
    figure5_lambda_vs_te(sweep_results)
