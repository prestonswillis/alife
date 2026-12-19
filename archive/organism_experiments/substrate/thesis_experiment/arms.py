from reward import TAU

from runner import DEFAULT_G, DEFAULT_KAPPA, evaluate_reloaded, uniform_T

TAU_DELTA = 0.05


def run_four_arms(theta, u, v, seed=42, G_arm=DEFAULT_G, kappa_arm=DEFAULT_KAPPA, model="gray_scott"):
    N = 32
    T_uniform = uniform_T(N, value=0.5)

    arm1 = evaluate_reloaded(theta, u, v, G=0.0, kappa=0.0, seed=seed, model=model)
    arm2 = evaluate_reloaded(theta, u, v, G=G_arm, kappa=0.0, seed=seed + 1, model=model)
    arm3 = evaluate_reloaded(
        theta, u, v, G=0.0, kappa=kappa_arm, seed=seed + 2, T_field=T_uniform, model=model
    )
    arm4 = evaluate_reloaded(theta, u, v, G=G_arm, kappa=kappa_arm, seed=seed + 3, model=model)

    arms = {
        "ness": arm1,
        "gradient_only": arm2,
        "coupling_only": arm3,
        "interaction": arm4,
    }
    phis = {name: arms[name]["Phi"] for name in arms}
    max_arms_123 = max(phis["ness"], phis["gradient_only"], phis["coupling_only"])
    delta_phi = phis["interaction"] - phis["ness"]
    interaction_margin = phis["interaction"] - max_arms_123

    necessity_pass = (
        phis["ness"] < TAU
        and phis["gradient_only"] < TAU
        and phis["coupling_only"] < TAU
    )
    sufficiency_pass = phis["interaction"] >= TAU
    interaction_pass = interaction_margin > TAU_DELTA

    return {
        "arms": arms,
        "phis": phis,
        "delta_phi": delta_phi,
        "interaction_margin": interaction_margin,
        "necessity_pass": necessity_pass,
        "sufficiency_pass": sufficiency_pass,
        "interaction_pass": interaction_pass,
        "G_arm": G_arm,
        "kappa_arm": kappa_arm,
    }
