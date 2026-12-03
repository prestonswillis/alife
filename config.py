# Configuration constants for the cargo-lattice experiment
# World Configuration
WORLD_SIZE = 32

# Source at center; dest orbits continuously around it
CENTER_X = WORLD_SIZE // 2
CENTER_Y = WORLD_SIZE // 2
CARGO_SOURCE = (CENTER_X, CENTER_Y)  # (x, y)
# Initial dest angle uses this radius (cells on WORLD_SIZE); scaled on train worlds
DEST_ORBIT_RADIUS = max(4, WORLD_SIZE // 4)
DEST_ORBIT_PERIOD = 4  # discrete pads around source (E/S/W/N)
CARGO_DEST = (CENTER_X + DEST_ORBIT_RADIUS, CENTER_Y)  # initial pad (x, y)
# If False: deposit does not rotate dest; episode ends and the next pad start is a fresh sim.
DEST_ADVANCE_ON_DEPOSIT = False
CNN_END_EPISODE_ON_DEPOSIT = True  # fitness/eval: stop ticks after first delivery

# Hidden NCA state (single channel)
HIDDEN_CHANNELS = 2
CONV1_ACTIVATION = "linear"  # relu drops the negative half of a signed anode difference
# Field training curriculum: a gap stage advances at this stage score, or after this many steps.
CURRICULUM_ADVANCE = 0.9
CURRICULUM_STAGE_STEPS = 100
# PID trajectory loss weights on the post-arrival cathode window:
# P = per-tick MSE, I = steady-state bias (mean signed error)^2, D = oscillation (c_t - c_{t-1})^2.
PID_KP = 1.0
PID_KI = 0.5
PID_KD = 1.0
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
# Evolution engine: "es_hyperneat" (default) or legacy "ga"
TRAIN_ENGINE = "es_hyperneat"
CNN_POPULATION_SIZE = 25  # legacy GA pop; ES uses ES_POPULATION_SIZE
CNN_MUTATION_RATE = 0.003  # legacy GA
CNN_MUTATION_MAGNITUDE = 0.3  # legacy GA continuous mut
CNN_TRAINING_EPOCHS = 200
CNN_TRAINING_MAX_TIME = 20

# The CPPN class stays for the evolutionary engine. Field training does not
# copy it into the convolution or save it; that run learns the conv weights.
CPPN_ENABLED = False

# Fixed FitzHugh-Nagumo excitable medium drives the viewer sim (see excitable.py).
# Set False to run the learned CNN update in the viewer instead. Training is unchanged.
EXCITABLE_MEDIUM = True
EXCITABLE_TICKS_PER_STEP = 1   # 1 medium tick per viewer tick (~5-tick refractory)
EXCITABLE_INPUT_GAIN = 1.0     # anode drive -> input current on the medium
EXCITABLE_STIM_RADIUS = 2      # anode current is spread over a (2r+1)^2 patch

# Excitable training (main.py --train, the viewer's TRAIN / NEW JOB).
# EXCITABLE_MUX = True: gradient-steered 1-to-2 packet multiplexer (A -> C1 if S>=0 else C2).
EXCITABLE_MUX = True
EXCITABLE_MUX_HORIZON = 22      # medium ticks per mux trial (~3-4 5t pulses for causal matching)
EXCITABLE_MUX_BATCH = 16
EXCITABLE_MUX_LR = 3e-3
EXCITABLE_TRAIN_HORIZON = 16    # legacy scalar max(a, b) horizon
EXCITABLE_TRAIN_BATCH = 32
EXCITABLE_TRAIN_LR = 1e-2
EXCITABLE_HELDOUT_N = 64        # fixed held-out pairs scored every step
EXCITABLE_TRANSFER_GAPS = (3, 5, 6)  # other anode gaps, scored but never trained on

# HyperNEAT / ES-HyperNEAT (NEAT evolves CPPN).
# False (default): classic HyperNEAT — CPPN patterns CargoCNN kernels (GPU eval).
# True: PUREPLES ES-HyperNEAT QuadTree substrate phenotype (CPU-bound).
ES_EVOLVABLE_SUBSTRATE = False
ES_POPULATION_SIZE = 32
ES_SIGMA = 0.08  # unused (legacy)
ES_LR = 0.05  # unused (legacy)
ES_HIDDEN_START = 2  # unused (legacy)
ES_HIDDEN_MAX = 16  # unused (legacy)
ES_COMPLEXIFY_EVERY = 2  # unused — NEAT mutates topology every generation
CPPN_LEO_THRESHOLD = 0.0  # unused (legacy)
# Per-pad: score = DEPOSIT_COEF * deps − RMSD_EPS * meanRMSD.
# Soft mean→min: α = clip(mean_deps / GATE, 0, 1);
# fitness = (1−α)*mean(score) + α*min(score). Early deposits visible; later weak pad gates.
CNN_FITNESS_DEPOSIT_COEF = 50.0
CNN_FITNESS_RMSD_EPS = 0.1
CNN_FITNESS_SOFTMIN_GATE = 1.0  # mean_deps at which aggregation is fully min
# Pad starts for GA/ES fitness (fresh world+hidden each). No in-episode 90° hop.
# Indices into DEST_ORBIT_PERIOD: 0=east, 1=south, 2=west, 3=north (ω=π/2).
# East+west only → must solve both pads across separate episodes.
CNN_FITNESS_ALL_PADS = True  # ignored when CNN_FITNESS_PAD_INDICES is set
CNN_FITNESS_PAD_INDICES = (0, 2)  # east, west; None → all pads if ALL_PADS else (0,)
# Per-dest score (pad_agg="episode"): delivered * (DELIVER_BASE + SPEED_BONUS * (1 − t/T)) − RMSD_EPS*meanRMSD
# Episode fitness = min(dest scores) + EPISODE_MEAN_WEIGHT * mean(dest scores).
CNN_FITNESS_DELIVER_BASE = 50.0
CNN_FITNESS_SPEED_BONUS = 50.0
CNN_FITNESS_EPISODE_MEAN_WEIGHT = 0.5
CNN_FITNESS_PAD_AGG = "mean"  # "mean" | "softmin" | "episode" | "min"
CNN_FITNESS_LAYOUTS = 1
CNN_FITNESS_LAYOUT_SEED = 42
# Legacy ternary GA alphabet (ignored when TRAIN_ENGINE=es_hyperneat).
CPPN_DISCRETE = False
CPPN_DISC_VALUES = (-1.0, 0.0, 1.0)
TRAIN_WORLD_SIZE = 24
# Viewer runs on the training world so source/dest geometry matches what the GA scored.
VIEWER_WORLD_SIZE = TRAIN_WORLD_SIZE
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
