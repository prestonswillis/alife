# Configuration constants for the cargo-lattice experiment
# World Configuration
WORLD_SIZE = 32

# Source at center; dest orbits continuously around it
CENTER_X = WORLD_SIZE // 2
CENTER_Y = WORLD_SIZE // 2
CARGO_SOURCE = (CENTER_X, CENTER_Y)  # (x, y)
# Initial dest angle uses this radius (cells on WORLD_SIZE); scaled on train worlds
DEST_ORBIT_RADIUS = max(4, WORLD_SIZE // 4)
DEST_ORBIT_PERIOD = 4  # deposits per full revolution → 90° per delivery
CARGO_DEST = (CENTER_X + DEST_ORBIT_RADIUS, CENTER_Y)  # initial pad (x, y)

# Hidden NCA state (single channel)
HIDDEN_CHANNELS = 1
CONV1_ACTIVATION = "gaussian"  # GA baseline; RL used relu + DEST_INPUT_GAIN=5
DEST_INPUT_GAIN = 1.0

# Rendering Configuration
RENDERING_FPS = 30
RENDERING_BASE_FPS = 60
PIXEL_SCALE = 255
PIXEL_SCALE_FACTOR = int(32 / WORLD_SIZE * 20)

# OpenGL Configuration
OPENGL_CLEAR_COLOR_R = 0.0
OPENGL_CLEAR_COLOR_G = 0.0
OPENGL_CLEAR_COLOR_B = 0.0
OPENGL_CLEAR_COLOR_A = 1.0

# Performance Configuration
GPU_CACHE_CLEAR_INTERVAL = 10
DEVICE_TYPE = "mps"  # "mps", "cuda", or "cpu"
DEBUG_PRINT_INTERVAL = 10

# CNN Training Configuration
CNN_POPULATION_SIZE = 25
CNN_MUTATION_RATE = 0.003  # ~1.5 loci/child on 487 params; 0.02 (~10) cliffed elites
CNN_MUTATION_MAGNITUDE = 0.3  # unused when CPPN_DISCRETE (flip to a different alphabet symbol)
CNN_TRAINING_EPOCHS = 100
CNN_TRAINING_MAX_TIME = 200
# Per-pad: DEPOSIT*deps + PROGRESS*sum(leg_progress) + CLOSE*ΣΔcloseness − RMSD_EPS*meanRMSD.
# leg_progress ∈ [0,1] per cargo life (sum, not mean — unfinished legs aren't diluted).
# Δcloseness = max(0, rmsd_prev − rmsd) each tick (oracle distance; denser blind-approach gradient).
# Episode fitness = min over pad starts (bottleneck) so strong pads cannot carry weak ones.
CNN_FITNESS_DEPOSIT_COEF = 50.0
CNN_FITNESS_PROGRESS_COEF = 25.0  # full closed leg ≈ half a deposit
CNN_FITNESS_CLOSE_COEF = 2.0  # per unit RMSD closed tick-to-tick
CNN_FITNESS_RMSD_EPS = 0.1
# Evaluate DEST_ORBIT_PERIOD independent pad starts (fresh hidden each); aggregate with min.
# Within a start, dest still advances 90° per deposit (orbit not frozen).
CNN_FITNESS_ALL_PADS = True
CNN_FITNESS_PAD_AGG = "min"  # "min" | "mean"
CNN_FITNESS_LAYOUTS = 1
CNN_FITNESS_LAYOUT_SEED = 42
# Ternary CPPN genome: each weight/bias ∈ alphabet (finite hops, not R^N).
CPPN_DISCRETE = True
CPPN_DISC_VALUES = (-1.0, 0.0, 1.0)
TRAIN_WORLD_SIZE = 24
TRAIN_HEADLESS = True
TRAIN_WORKER_COUNT = None
TRAIN_WORKER_MAX_TASKS = 8

# RL: CNN kernels are the policy (train conv weights directly)
RL_EPISODES = 2000
RL_MAX_TIME = 200
RL_LR = 2e-4
RL_GAMMA = 0.99
RL_ENTROPY_COEF = 0.01
# Hold T until all pads greedy-hit; failed-ep REINFORCE was wiping dest-conditioning.
RL_TEMPERATURE = 0.12
RL_TEMPERATURE_END = 0.04
RL_TEMPERATURE_ANNEAL_EPISODES = 200  # counted only after greedyPads == period
# Training-only CE toward dest step (geodesic); not a GPS input channel.
RL_AUX_DEST_DIR_COEF = 0.75
RL_BASELINE_MOMENTUM = 0.95
# False: always update — above-baseline-only froze learning once all pads failed.
RL_UPDATE_ONLY_ABOVE_BASELINE = False
# Allow Δcloseness REINFORCE without deposit — needed once dest leaves 3×3 RF.
RL_REINFORCE_REQUIRE_DEPOSIT = False
# Reload pads* elite if greedy coverage regresses.
RL_RESTORE_ON_PAD_REGRESS = True
RL_DIST_REWARD_SCALE = 1.0   # light shaping: reward += scale * (rmsd_before_move - rmsd_after_move)
# Deposit >> one approach (~orbit radius); finishing must dominate dense Δcloseness.
RL_DEPOSIT_REWARD = 50.0
# Curriculum: start with dest adjacent (visible in 3×3), grow so hidden must relay.
# Not GPS — still a local dest pulse; radius is the only knob.
RL_ORBIT_RADIUS_START = 1.25  # solid 4/4 in-RF; grow only after mastery
RL_ORBIT_RADIUS_END = 0      # 0 → use CargoManager default for train world
RL_ORBIT_HOLD_UNTIL_ALL_PADS = True
RL_ORBIT_MIN_HOLD_EPISODES = 100  # longer stabilize before out-of-RF jump
RL_ORBIT_MAX_HOLD_EPISODES = 9999  # effectively: only advance on all-pads
RL_ORBIT_RETREAT_EPISODES = 150  # if stuck below all-pads this long, step radius back
RL_ORBIT_RADIUS_STEP = 0.25
# Hidden-only CNN ticks before each cargo move. Scale with radius so a beacon can
# form near dest and enter the source 3×3 before the first handoff (no GPS inputs).
RL_SENSE_STEPS_PER_RADIUS = 1.0  # sense_steps = max(0, round(r * this) - 1)
# At out-of-RF radii, force at least this many sense ticks.
RL_SENSE_STEPS_MIN_OUT_OF_RF = 3
# Oversample pads that failed last greedy eval.
RL_FAIL_PAD_OVERSAMPLE = 1.0
RL_HIDDEN_NEAR_DEST_REWARD = 0.5  # beacon shaping
# Train-only BCE: push hidden logits ON at dest + Moore ring (local beacon).
RL_AUX_HIDDEN_BEACON_COEF = 1.0
RL_RESTORE_REGRESS_MIN = 2
RL_SAVE_EVERY = 50
RL_LOG_EVERY = 5
RL_TRAIN_WORLD_SIZE = TRAIN_WORLD_SIZE
