"""
Inspect CMA-ES generations 1-30 (generations 0-29 in logs).

Usage:
  cd substrate/option_b
  python inspect_generations.py
  python inspect_generations.py --run 0 --gen-start 0 --gen-end 29 --top-k 5
"""

import argparse
import os
import pickle

import pandas as pd

from reward import TAU

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
TRAJECTORY_PATH = os.path.join(RESULTS_DIR, "optimization_trajectory.pkl")
CSV_PATH = os.path.join(RESULTS_DIR, "optimization_trajectory.csv")


def load_trajectory():
    if os.path.isfile(TRAJECTORY_PATH):
        with open(TRAJECTORY_PATH, "rb") as f:
            runs = pickle.load(f)
        rows = []
        for run in runs:
            for t in run["trajectory"]:
                rows.append(t)
        return pd.DataFrame(rows)
    if os.path.isfile(CSV_PATH):
        return pd.read_csv(CSV_PATH)
    raise FileNotFoundError(
        f"No trajectory found. Run main.py first.\n  Expected: {TRAJECTORY_PATH}"
    )


def inspect(df, run_id, gen_start, gen_end, top_k):
    sub = df[(df["run_id"] == run_id) & (df["generation"] >= gen_start) & (df["generation"] <= gen_end)]
    if len(sub) == 0:
        print(f"No data for run_id={run_id}, generations {gen_start}-{gen_end}")
        return

    print(f"\n=== Run {run_id} | generations {gen_start}-{gen_end} ===\n")

    col = "delta_phi" if "delta_phi" in sub.columns else "delta_r"
    max_by_gen = sub.groupby("generation")[col].max()
    print(f"1) max({col}) per generation")
    print(max_by_gen.to_string())
    diffs = max_by_gen.diff().dropna()
    n_up = int((diffs > 0).sum())
    n_flat = int((diffs == 0).sum())
    n_down = int((diffs < 0).sum())
    print(
        f"\n   Step-to-step: {n_up} up, {n_flat} flat, {n_down} down "
        f"(of {len(diffs)} transitions)"
    )
    if len(max_by_gen) >= 2:
        trend = max_by_gen.iloc[-1] - max_by_gen.iloc[0]
        print(f"   Net change gen {gen_start}→{gen_end}: {trend:+.4f}")

    print(f"\n2) Attractor types among top-{top_k} ΔR per generation")
    has_attractor = "attractor_driven" in sub.columns
    if not has_attractor:
        print("   (attractor columns missing — re-run optimization with updated optimizer.py)")
    else:
        for gen, group in sub.groupby("generation"):
            top = group.nlargest(top_k, col)
            driven_counts = top["attractor_driven"].value_counts().to_dict()
            control_counts = top["attractor_control"].value_counts().to_dict()
            print(f"   gen {gen}: driven={driven_counts}  control={control_counts}")

        all_top = sub.groupby("generation", group_keys=False).apply(
            lambda g: g.nlargest(top_k, col)
        )
        print("\n   Pooled top-k across window:")
        print("   driven:", all_top["attractor_driven"].value_counts(normalize=True).round(3).to_dict())
        print("   control:", all_top["attractor_control"].value_counts(normalize=True).round(3).to_dict())

    phi_col = "Phi_ness" if "Phi_ness" in sub.columns else "R_control"
    driven_col = "Phi_inter" if "Phi_inter" in sub.columns else "R_driven"
    print(f"\n3) Φ(NESS) for top-{top_k} {col} candidates")
    top_rows = sub.groupby("generation", group_keys=False).apply(
        lambda g: g.nlargest(top_k, col)
    )
    print(top_rows.groupby("generation")[phi_col].agg(["mean", "max", "min"]).to_string())
    frac_below = (top_rows[phi_col] < TAU).mean()
    print(f"\n   Fraction with Φ(NESS) < τ ({TAU}): {frac_below:.1%}")
    offenders = top_rows[top_rows[phi_col] >= TAU]
    if len(offenders) > 0:
        print(f"   Warning: {len(offenders)} top-k rows have Φ(NESS) ≥ τ")
        print(offenders[["generation", col, phi_col, driven_col]].head(10).to_string(index=False))
    else:
        print("   All top-k candidates keep R(G=0) below τ in this window.")


def main():
    parser = argparse.ArgumentParser(description="Inspect CMA-ES generations 1-30")
    parser.add_argument("--run", type=int, default=None, help="Single run_id (default: all)")
    parser.add_argument("--gen-start", type=int, default=0, help="First generation (0-indexed)")
    parser.add_argument("--gen-end", type=int, default=29, help="Last generation inclusive")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    df = load_trajectory()
    run_ids = [args.run] if args.run is not None else sorted(df["run_id"].unique())
    for run_id in run_ids:
        inspect(df, run_id, args.gen_start, args.gen_end, args.top_k)


if __name__ == "__main__":
    main()
