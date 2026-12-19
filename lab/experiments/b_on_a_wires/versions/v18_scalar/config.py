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
CURRICULUM_FIXED_FRAC = 0.50    # upper limit on the fixed phase (fraction of steps)
CURRICULUM_SOLVED_STEPS = 20    # go random early once the fixed layout is solved this many steps in a row

# Bright isotropic medium for warmup beacons and run-time B (B should flood as a CA cue).
# A's cfg_g_head prior is separate and mid-bright: enough cold-start arrival without a full flood.
DEFAULT_G = 0.65           # beacons + B channel floor
A_INIT_G = 0.40            # cfg_g_head bias only (A's isotropic prior; not as bright as B)

# Lean router (arch ..._resistive_v16): both automata keep h without the learned decay alpha, and A's
# threshold is the configured baseline only (no run-time theta corrections). True/True is v14.
CA_DECAY = False
RUN_THETA = False
# B's run-time potential flows on A's learned g and theta (own channel, no cross-talk) instead of
# flooding a fixed bright medium (arch ..._shared_v17). Warmup beacons stay on the bright medium.
B_SHARED = True

# Conductance cost in the loss (Hu & Cai 2013 form): + G_COST * mean over A's cells, directions and run
# ticks of (g/g_max)^G_COST_GAMMA. gamma < 1 favours a few strong wires over many weak ones. 0 = off.
G_COST = 0.0
G_COST_GAMMA = 0.5

# One receiver gain per cell (arch ..._scalar_v18): I(x) = g(x) * sum_d u(x+d), with every cell leaking at
# the same fixed theta (0.35). Needs RUN_THETA = False. ENERGY_COST weights dissipated power mean((1+theta)u)
# over cells, both channels and run ticks (0 = off).
SCALAR_G = True
# Top of each cell's gain, g = G_MAX * sigmoid(logit). With theta 0.35 (leak 1.35), a 1-cell-wide wire relays at
# the full 1 cell/tick only for g >= ~1.5; at 0.78 it manages ~0.52, too slow for most random layouts in 96 ticks.
# Above 1.35 a cell with a single lit neighbour sustains itself, so wires need dark (low-g) cells beside them.
# Start subcritical (brief-like); the gated bistable ramp raises this toward BISTABLE_G_MAX.
G_MAX = 0.78
# Objective is BCE only (f7ff-style): no energy / contrast / settle / run-mod extras.
ENERGY_COST = 0.0
ENERGY_RAMP_STEPS = 200    # energy cost is off on the fixed layout, then ramps to ENERGY_COST over these steps
# Weight of -log(P_right / (P_right + P_wrong)): share of A's port-window power that lands at the port that
# should fire. On from step 1 (0 = off).
CONTRAST_COST = 0.0
# P and S are scored only over the last ticks of the run, from round(READOUT_START_FRAC * ROUTE_STEPS) on.
# 0.9 of 96 = tick 86: layout_solvable leaves 10 ticks of slack, so every layout can reach a port by then,
# but a pulse that already died does not count.
READOUT_START_FRAC = 0.9
# READOUT_SPEED > 0 replaces the fixed window with a per-layout deadline: each port is scored from
# ceil((|A-B| + |B-port|) / READOUT_SPEED) + READOUT_MARGIN ticks on (at least 10 ticks scored). The port that should
# fire must stay on through the whole window, the other must stay off. A wire at 1 cell/tick meets 0.8 with room.
READOUT_SPEED = 0.8
READOUT_MARGIN = 4
# Weight of mean |run CA logit shift| from the configured field: wires should come from the configuration
# network; the run network only gates them (0 = off).
RUN_MOD_COST = 0.0
# Weight of mean |u(t+1) - u(t)| (cells, both channels) from each episode's first readout deadline to the end: the
# medium should have settled by then. A creeping flood is charged along its front long before it reaches a port.
SETTLE_COST = 0.0

# Bistable medium ramp (f7ff-style): u' = x^n / (1 + x^n). Training moves n / A's g_max / beacon g from the
# starting model's values toward these targets in steps of 1 / HILL_RAMP_STEPS, only while the running training
# balanced accuracy is at least HILL_GATE. None = keep the starting medium (no ramp).
HILL_N = 2.0
BISTABLE_G_MAX = 2.0
BISTABLE_DEFAULT_G = 1.2
HILL_RAMP_STEPS = 500
HILL_GATE = 0.9
HILL_SLOPE_FLOOR = 0.05    # backward-only slope floor for dark cells; floor * 4 g_max / (1 + theta) < 1

# Training + held-out: class-balanced BCE on active cases only (10 pass + 11 divert). No 00/01.
# FN_WEIGHT > 1: "port should fire but didn't" costs more than "correctly stayed off" (P and S).
FN_WEIGHT = 2.0
TRAINING_STEPS = 2000
BATCH_SIZE = 16  # divisible by 2 (active cases per layout)
LEARNING_RATE = 1e-3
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
