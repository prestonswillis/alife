"""Configuration for the wave transistor on a soft resistive medium."""

# Lattice & Architecture
GRID_SIZE = 64
HIDDEN_DIM = 16
MLP_DIM = 64
WARMUP_STEPS = 128         # configuration time: the terminal beacons cross the layout before the run
ROUTE_STEPS = 96           # run length (ticks); long enough for detours past the gate
PULSE_RADIUS = 1

# Task: wave transistor. P fires iff A (signal) fires and B (gate) does not.
LAYOUT = "curriculum"      # "curriculum": fixed → random; "random"; "fixed"; "jitter"
CA_RESIDUAL_SCALE = 0.1    # max per-tick change in either CA's state (configuration and run)

# Curriculum (only when LAYOUT = "curriculum"): fixed → random (no jitter stage).
# Held-out eval stays on fully random layouts so the logged score is the real goal.
CURRICULUM_FIXED_FRAC = 0.50    # learn divert on the fixed layout before randomizing

# Bright isotropic medium for warmup beacons and run-time B (B should flood as a CA cue).
# A's cfg_g_head prior is separate and mid-bright: enough cold-start arrival without a full flood.
DEFAULT_G = 0.65           # beacons + B channel floor
A_INIT_G = 0.40            # cfg_g_head bias only (A's isotropic prior; not as bright as B)

# Training + held-out: class-balanced BCE on active cases only (10 pass + 11 divert). No 00/01.
# FN_WEIGHT > 1: "port should fire but didn't" costs more than "correctly stayed off" (P and S).
FN_WEIGHT = 2.0
# Coverage minimization: + COVERAGE_COST * mean(batch coverage), where coverage =
# u_trace.amax(dim=1).mean(...) (fraction of space-time activity). Encourages thinner wires.
# V2 used an adaptive drive_peak / CoverageMultiplier term (removed on brief-v3); this is the
# simple fixed-weight form. ~0.1–0.5 is moderate vs BCE (cov≈0.25 → +0.025–0.125 on the loss).
# 0 = off (thinning comes from the medium's lateral shunt instead).
COVERAGE_COST = 0.0
# Conductance cost in the loss (Hu & Cai 2013 form): + G_COST * mean over A's cells, directions
# and run ticks of (g/g_max)^G_COST_GAMMA. gamma < 1 favours a few strong wires over many weak
# ones. 0 = off — use SHUNT_K medium dynamics instead of an explicit g penalty.
G_COST = 0.0
G_COST_GAMMA = 0.5
# Grossberg (1973) on-center / off-surround ODE (E_exc B=1, E_inh=0):
#   I+ = CENTER_K * f(u) + sum_d g_d * f(u_neigh)     # on-center + config wires
#   I- = SHUNT_K * (Gaussian_surround_R,σ * f(u))     # wider off-surround
#   du/dt = -A u + (B-u) I+ - u I-   integrated exactly for GROSSBERG_DT per tick
# Surround zeros Chebyshev<=SHUNT_EXCLUDE_RADIUS (on-center hole). No runtime CA.
SHUNT_K = 4.0
SHUNT_RADIUS = 3
SHUNT_SIGMA = 1.5
SHUNT_EXCLUDE_RADIUS = 1
CENTER_K = 2.0
# Faster-than-linear (square) extinguishes waveguides under this hybrid I+/I-; identity
# keeps the cited ODE + OCOS anatomy while still propagating. Square remains CLI-selectable.
SHUNT_SIGNAL = "identity"
GROSSBERG_DT = 1.0
TRAINING_STEPS = 2000
BATCH_SIZE = 16  # divisible by the active cases per layout (2 for transistor, 4 for xor)
# Task for --train. "transistor": inputs A (signal) and B; S = A and B, P = A and not B (the brief's task).
# "xor": inputs A (signal), B and C; S = A and (B xor C), P = A and not (B xor C).
TRAIN_TASK = "transistor"
LEARNING_RATE = 3e-4
LR_WARMUP_STEPS = 50       # learning rate ramps up linearly over these steps (fresh or resumed runs)
SURROGATE_BETA = 0.0       # 0 = exact gradients (default). >0: surrogate threshold derivative height/(1+beta|x|)^2
SURROGATE_HEIGHT = 0.3     # dampening: keeps backward gain per tick < 1 so gradients don't explode
EVAL_EVERY = 10
SAVE_EVERY = 25
HELDOUT_N = 128             # 64 held-out layouts x 2 active cases when LAYOUT = "random"

# Viewer Configuration
VIEWER_WORLD_SIZE = GRID_SIZE
VIEWER_CANVAS_SIZE = 512
PIXEL_SCALE_FACTOR = max(1, VIEWER_CANVAS_SIZE // VIEWER_WORLD_SIZE)
RENDERING_FPS = 30
RENDERING_BASE_FPS = 60
DEBUG_PRINT_INTERVAL = 10

# OpenGL Configuration
OPENGL_CLEAR_COLOR_R = 0.0
OPENGL_CLEAR_COLOR_G = 0.0
OPENGL_CLEAR_COLOR_B = 0.0
OPENGL_CLEAR_COLOR_A = 1.0

# Device Configuration
DEVICE_TYPE = "mps"  # "mps", "cuda", or "cpu"
