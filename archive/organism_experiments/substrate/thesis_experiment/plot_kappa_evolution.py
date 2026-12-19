import os

import matplotlib.pyplot as plt
import pandas as pd

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
PKL = os.path.join(RESULTS_DIR, "kappa_evolution.pkl")


def main():
    import pickle

    with open(PKL, "rb") as f:
        result = pickle.load(f)
    traj = pd.DataFrame(result["trajectory"])
    best_by_gen = traj.groupby("generation").apply(
        lambda g: g.loc[g["delta_phi"].idxmax()]
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(best_by_gen["generation"], best_by_gen["kappa"], "o-")
    axes[0].set_xlabel("generation")
    axes[0].set_ylabel("κ")
    axes[0].set_title(f"κ* → {result['kappa_star']:.4f}")
    axes[1].plot(best_by_gen["generation"], best_by_gen["delta_phi"], "o-")
    axes[1].set_xlabel("generation")
    axes[1].set_ylabel("ΔΦ")
    axes[1].set_title(f"ΔΦ* → {result['delta_phi_star']:.4f}")
    fig.tight_layout()
    os.makedirs(os.path.join(RESULTS_DIR, "figures"), exist_ok=True)
    fig.savefig(os.path.join(RESULTS_DIR, "figures", "kappa_evolution.png"), dpi=300)
    plt.close(fig)
    print("Saved results/figures/kappa_evolution.png")


if __name__ == "__main__":
    main()
