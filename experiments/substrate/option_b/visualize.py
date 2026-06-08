import os

import matplotlib.pyplot as plt
import numpy as np

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "results", "figures")
DPI = 300

CONTROL_NAMES = [
    "baseline",
    "reversed_gradient",
    "decoupled",
    "half_gradient",
    "random_gradient",
]


def _ensure_dir():
    os.makedirs(FIGURES_DIR, exist_ok=True)


def figure1_delta_r_vs_generation(runs):
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(10, 6))
    for run in runs:
        traj = run["trajectory"]
        gens = [t["generation"] for t in traj]
        best_by_gen = {}
        for t in traj:
            g = t["generation"]
            if g not in best_by_gen or t["delta_r"] > best_by_gen[g]:
                best_by_gen[g] = t["delta_r"]
        gen_sorted = sorted(best_by_gen.keys())
        vals = [best_by_gen[g] for g in gen_sorted]
        ax.plot(gen_sorted, vals, label=f"run {run['run_id']}")
    ax.set_xlabel("Generation")
    ax.set_ylabel("best ΔR")
    ax.set_title("CMA-ES: best ΔR vs generation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig1_delta_r_vs_generation.png"), dpi=DPI)
    plt.close(fig)


def figure2_delta_r_vs_g(gradient_result, theta_star):
    _ensure_dir()
    G_vals = [p["G"] for p in gradient_result["g_curve"]]
    delta_rs = [p["delta_r"] for p in gradient_result["g_curve"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(G_vals, delta_rs, "o-", markersize=4)
    ax.axhline(0.05, color="r", linestyle="--", label="τ=0.05")
    ax.set_xlabel("G")
    ax.set_ylabel("ΔR")
    ax.set_title(
        f"θ*=({theta_star[0]:.3f},{theta_star[1]:.3f},{theta_star[2]:.3f},{theta_star[3]:.3f})"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig2_delta_r_vs_g.png"), dpi=DPI)
    plt.close(fig)


def figure3_local_slices(local_slices):
    _ensure_dir()
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.ravel()
    for ax, (dim_name, slice_data) in zip(axes, local_slices.items()):
        vals = [p["param_value"] for p in slice_data]
        delta_rs = [p["delta_r"] for p in slice_data]
        ax.plot(vals, delta_rs, "o-", markersize=3)
        ax.set_xlabel(dim_name)
        ax.set_ylabel("ΔR")
        ax.set_title(f"ΔR slice along {dim_name}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig3_local_slices.png"), dpi=DPI)
    plt.close(fig)


def figure4_spatial_u_bar(r_driven, r_control, theta_star):
    _ensure_dir()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    im0 = axes[0].imshow(r_control["u_bar"], origin="lower", cmap="coolwarm")
    axes[0].set_title("G=0 (control)")
    im1 = axes[1].imshow(r_driven["u_bar"], origin="lower", cmap="coolwarm")
    axes[1].set_title("G=1.0 (driven)")
    fig.suptitle(
        f"θ*=({theta_star[0]:.2f},{theta_star[1]:.2f},{theta_star[2]:.2f},{theta_star[3]:.2f})"
    )
    fig.colorbar(im0, ax=axes[0], fraction=0.046)
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig4_spatial_u_bar.png"), dpi=DPI)
    plt.close(fig)


def figure5_pca_trajectory(runs):
    _ensure_dir()
    thetas = []
    delta_rs = []
    for run in runs:
        for t in run["trajectory"]:
            thetas.append(t["theta"])
            delta_rs.append(t["delta_r"])
    thetas = np.array(thetas)
    delta_rs = np.array(delta_rs)
    centered = thetas - thetas.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt[:2].T
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(proj[:, 0], proj[:, 1], c=delta_rs, cmap="plasma", s=10, alpha=0.6)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Evaluated θ (PCA) colored by ΔR")
    fig.colorbar(sc, ax=ax, label="ΔR")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig5_pca_scatter.png"), dpi=DPI)
    plt.close(fig)


def figure6_controls_heatmap(controls):
    _ensure_dir()
    metric_names = ["R", "TE", "AIS", "lambda", "SC"]
    data = np.zeros((len(CONTROL_NAMES), len(metric_names)))
    for i, cname in enumerate(CONTROL_NAMES):
        c = controls[cname]
        data[i, 0] = c["R"]
        data[i, 1] = c["metrics"]["TE"]
        data[i, 2] = c["metrics"]["AIS"]
        data[i, 3] = c["metrics"]["lambda"]
        data[i, 4] = c["metrics"]["SC"]
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(data, aspect="auto", cmap="coolwarm")
    ax.set_xticks(range(len(metric_names)))
    ax.set_xticklabels(metric_names)
    ax.set_yticks(range(len(CONTROL_NAMES)))
    ax.set_yticklabels(CONTROL_NAMES)
    ax.set_title("Control condition metrics")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig6_controls_heatmap.png"), dpi=DPI)
    plt.close(fig)


def generate_all_figures(runs, theta_star, r_driven, r_control, gradient_result, local_slices, controls):
    figure1_delta_r_vs_generation(runs)
    figure2_delta_r_vs_g(gradient_result, theta_star)
    figure3_local_slices(local_slices)
    figure4_spatial_u_bar(r_driven, r_control, theta_star)
    figure5_pca_trajectory(runs)
    figure6_controls_heatmap(controls)
