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

# Bistable medium: u' = x^n / (1 + x^n) with n = 2 in every phase and channel, so dark is stable and lit
# regions sit at a separate high level. A front needs c = 4 g / (1 + theta) of about 3 to cross open medium
# or a 3-wide wire, and g of about 2 for a 1-wide wire, so A's g_max and the beacons' g rise with n.
# Training moves the medium there from the starting model's values in steps of 1 / HILL_RAMP_STEPS, only
# while the running training balanced accuracy is at least HILL_GATE. None = keep the starting medium.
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
