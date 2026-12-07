"""Configuration for the wave transistor on a learned excitable medium."""

# Lattice & Architecture
GRID_SIZE = 64
HIDDEN_DIM = 16
MLP_DIM = 64
WARMUP_STEPS = 128         # configuration time: the terminal beacons cross the layout before the run
ROUTE_STEPS = 96           # run length (ticks); long enough for detours past the gate
PULSE_RADIUS = 1

# Task: wave transistor. P fires iff A (signal) fires and B (gate) does not.
LAYOUT = "fixed"           # "fixed": the default transistor layout; "random": fully random solvable layouts
CA_RESIDUAL_SCALE = 0.1    # max per-tick change in either CA's state (configuration and run)

# Training: class-balanced BCE on the real (sharp) medium, with surrogate gradients.
TRAINING_STEPS = 2000
BATCH_SIZE = 16
LEARNING_RATE = 3e-4
LR_WARMUP_STEPS = 50       # learning rate ramps up linearly over these steps (fresh or resumed runs)
SURROGATE_BETA = 0.0       # 0 = exact gradients (default). >0: surrogate threshold derivative height/(1+beta|x|)^2
SURROGATE_HEIGHT = 0.3     # dampening: keeps backward gain per tick < 1 so gradients don't explode
COVERAGE_TARGET = 0.15     # coverage below this is not penalised (firing episodes only)
ARRIVAL_ON = 0.95          # coverage weight grows only while P's peak >= this when it should fire
ARRIVAL_OFF = 0.05         # ... and <= this when it should stay silent
DRIVE_MARGIN = 0.1         # coverage penalises cell drive on A's channel above -DRIVE_MARGIN
COV_LAMBDA_UP = 0.002      # coverage weight: += this per step while the margins hold
COV_LAMBDA_DOWN = 0.5      # coverage weight: *= this on any step they slip
COV_LAMBDA_MAX = 1.0
EVAL_EVERY = 10
SAVE_EVERY = 25
HELDOUT_N = 128             # 32 held-out layouts x 4 cases when LAYOUT = "random"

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
