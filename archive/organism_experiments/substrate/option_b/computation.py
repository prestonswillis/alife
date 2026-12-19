"""
Legacy verdict labels. Thesis-aligned labels: see ../THESIS_SPEC.md
(phase_transition | substrate_intrinsic | interaction_unstable | no_transition).
"""

from controls import controls_pass
from reward import TAU


def assign_computation_source(r_driven, r_control, controls):
    R_driven = r_driven["R"]
    R_control = r_control["R"]
    delta_r = R_driven - R_control

    if R_control > TAU:
        return "substrate_intrinsic"

    if R_driven > TAU and R_control < TAU:
        decoupled_R = controls["decoupled"]["R"]
        if decoupled_R <= TAU and controls_pass(controls, R_driven, R_control):
            return "gradient_driven"
        return "ambiguous"

    if delta_r > TAU:
        return "ambiguous"

    return "substrate_intrinsic"
