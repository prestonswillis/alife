import os

import matplotlib.pyplot as plt
import numpy as np

from reward import TAU

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "results", "figures")
DPI = 300


def _ensure():
    os.makedirs(FIGURES_DIR, exist_ok=True)


def fig_ness(ness):
    _ensure()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(ness["u_bar"], origin="lower", cmap="coolwarm")
    mat = ness.get("material")
    if mat and ness.get("model") == "gray_scott":
        title = f"Gray-Scott NESS F={mat['F']} k={mat['k']} | Φ={ness['Phi_ness']:.3f}"
    else:
        title = f"NESS ū | Φ={ness['Phi_ness']:.3f}"
    ax.set_title(f"{title} | {ness['attractor_type']}")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig1_ness.png"), dpi=DPI)
    plt.close(fig)


def fig_four_arms(arms_result):
    _ensure()
    names = ["ness", "gradient_only", "coupling_only", "interaction"]
    labels = ["NESS", "G only", "κ only", "G+κ"]
    phis = [arms_result["phis"][n] for n in names]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, phis, color=["#4c72b0", "#55a868", "#c44e52", "#8172b3"])
    ax.axhline(TAU, color="r", linestyle="--", label=f"τ={TAU}")
    ax.set_ylabel("Φ (R)")
    ax.set_title("Four-arm necessity / sufficiency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig2_four_arms.png"), dpi=DPI)
    plt.close(fig)


def fig_manifold(manifold):
    _ensure()
    G = manifold["G_values"]
    K = manifold["kappa_values"]
    phi = manifold["phi_grid"]
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(
        phi.T,
        origin="lower",
        aspect="auto",
        extent=[G[0], G[-1], K[0], K[-1]],
        cmap="viridis",
    )
    ax.contour(
        G,
        K,
        phi.T,
        levels=[TAU],
        colors="white",
        linewidths=1.5,
    )
    ax.set_xlabel("G")
    ax.set_ylabel("κ")
    ax.set_title("Φ(G, κ) with Φ=τ contour")
    fig.colorbar(im, ax=ax, label="Φ")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig3_manifold.png"), dpi=DPI)
    plt.close(fig)


def fig_kappa_slices(manifold, G_slices=(0.5, 1.0, 1.5)):
    _ensure()
    fig, ax = plt.subplots(figsize=(8, 5))
    for G in G_slices:
        if G in manifold["G_values"]:
            gi = manifold["G_values"].index(G)
            ax.plot(
                manifold["kappa_values"],
                manifold["phi_grid"][gi, :],
                "o-",
                label=f"G={G}",
                markersize=3,
            )
    ax.axhline(TAU, color="r", linestyle="--", label="τ")
    ax.set_xlabel("κ")
    ax.set_ylabel("Φ")
    ax.set_title("Φ(κ) slices")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig4_kappa_slices.png"), dpi=DPI)
    plt.close(fig)


def fig_controls(controls_result):
    _ensure()
    names = list(controls_result["controls"].keys()) + ["interaction"]
    data = [controls_result["controls"][n]["Phi"] for n in controls_result["controls"]]
    data.append(controls_result["interaction"]["Phi"])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(names, data)
    ax.axhline(TAU, color="r", linestyle="--")
    ax.set_ylabel("Φ")
    ax.set_title("Protocol D controls")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig6_controls.png"), dpi=DPI)
    plt.close(fig)


def generate_all(ness, arms_result, manifold, controls_result):
    fig_ness(ness)
    fig_four_arms(arms_result)
    if "G_values" in manifold:
        fig_manifold(manifold)
        fig_kappa_slices(manifold)
    fig_controls(controls_result)
