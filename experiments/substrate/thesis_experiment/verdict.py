from reward import TAU

from controls import controls_pass


def assign_verdict(ness, arms_result, manifold, controls_result):
    if not ness["eligible"]:
        return "substrate_intrinsic", {
            "reason": "Phi_NESS >= tau",
            "Phi_ness": ness["Phi_ness"],
        }

    arms = arms_result
    if not arms["necessity_pass"]:
        return "substrate_intrinsic", {
            "reason": "necessity failed (arm 1-3)",
            "phis": arms["phis"],
        }

    phi_grid = manifold["phi_grid"]
    has_transition_point = bool((phi_grid >= TAU).any())

    if not arms["sufficiency_pass"]:
        if has_transition_point:
            return "interaction_unstable", {
                "reason": "arm4 failed at default (G,kappa) but grid has Phi>=tau",
            }
        return "no_transition", {
            "reason": "arm4 and manifold below threshold",
            "phis": arms["phis"],
        }

    interaction_phi = arms["phis"]["interaction"]
    controls = controls_result["controls"]
    if not controls_pass(interaction_phi, controls):
        return "interaction_unstable", {
            "reason": "controls failed",
            "Phi_interaction": interaction_phi,
        }

    if not has_transition_point:
        return "interaction_unstable", {
            "reason": "arms pass but no kappa* on manifold grid",
        }

    return "phase_transition", {
        "Phi_ness": ness["Phi_ness"],
        "phis": arms["phis"],
        "G_star": manifold["G_star"],
        "kappa_star": manifold["kappa_star"],
        "delta_phi": arms["delta_phi"],
    }
