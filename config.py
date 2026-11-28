# Configuration constants for the organism simulation
import random
# World Configuration
WORLD_SIZE = 72
ORGANISM_COUNT = 1

# Environment Configuration
ENVIRONMENT_TYPE = 5  # 1 = energy masks, 2 = sine waves, 3 = moving perlin noise, 4 = uniform, 5 = food patches + hazards
ENV_NOISE_THRESHOLD = 0
NOISE_SCALE = 0.01
QUANTIZATION_STEP = 0.01
NOISE_FREQUENCY_MULTIPLIER = 8
NOISE_OCTAVES = 6
NOISE_POWER = 1
# Sine terrain: larger values make center-to-edge exponential falloff gentler
TERRAIN_RADIAL_DECAY_SCALE = 1
PERLIN_NOISE_SCALE = 0.05  # Base scale for perlin noise
PERLIN_TIME_SPEED = 0.005  # Speed of perlin noise animation
PERLIN_FREQUENCY_VARIATION = 0  # How much frequency varies over time
PERLIN_AMPLITUDE_VARIATION = 0  # How much amplitude varies over time

# Coupling
K_MAX = 0.75      # max K_env, and max total of a cell's 8 energy conductances (higher = longer/branching threads)
K_OPEN_BIAS = 0.0      # shifted sigmoid: K = K_MAX * sigmoid(x - bias); 0 = unshifted (half open at x=0)
ENERGY_DECAY = 0.02   # γ: fraction of pumped lattice energy flux destroyed
METABOLIC_DECAY = 0.05  # μ: live-cell energy fraction paid into the sink per tick (lower = longer branching threads)
ENV_COUPLING_COST = 0.05  # extra upkeep fraction at full K_env (scales with K_env / K_MAX), so drinking is a choice
HIDDEN_CHANNELS = 3  # per-cell binary NCA state (step at 0), rendered as R, G, B
CONV1_ACTIVATION = "gaussian"  # "gaussian" (exp(-x^2), a bump: responds to a specific neighborhood sum) or "relu"

# Spawn organism at sine terrain peak by default
# For default NOISE_SCALE = 0.01, NOISE_FREQUENCY_MULTIPLIER = 3, peaks are at multiples of about 8
CENTER_X = WORLD_SIZE // 2
CENTER_Y = WORLD_SIZE // 2
ORGANISM_POSITIONS = [(CENTER_X, CENTER_Y) for i in range(ORGANISM_COUNT)]

# Reproduction Configuration
REPRODUCTION_THRESHOLD = 0.2  # need concentrated energy before claiming a cell (less blob fill)
DEATH_THRESHOLD = 0.05

# Terrain energy at the organism's starting position
STARTING_POSITION_TERRAIN_BOOST = 1.0
UNIFORM_TERRAIN_ENERGY = STARTING_POSITION_TERRAIN_BOOST  # Terrain value everywhere for environment type 4

# Environment type 5: fading home source + transient food patches + hidden hazards
# Restored d973-era difficulty (pre-harden): ring 6–16, food×4 r3, hazards×3 drain 0.3
PATCH_HOME_CLEARANCE = 6     # patches spawn in a ring around a starting position: farther than this...
PATCH_MAX_DISTANCE = 16      # ...and no farther than this
HOME_SOURCE_FADE_TICKS = 200 # home terrain falls linearly to 0 over this many ticks (0 = permanent)
FOOD_PATCH_COUNT = 4         # active food patches (respawn elsewhere when one expires)
FOOD_PATCH_RADIUS = 3
FOOD_PATCH_ENERGY = 1.0      # terrain value inside a food patch, refilled every tick while it lasts
FOOD_PATCH_LIFETIME = 60     # ticks
HAZARD_PATCH_COUNT = 3       # active hazards; cells can't perceive them, only feel the energy loss
HAZARD_PATCH_RADIUS = 3
HAZARD_PATCH_LIFETIME = 100  # ticks
HAZARD_DRAIN = 0.3           # fraction of a cell's energy destroyed per tick while standing on a hazard


# Rendering Configuration
RENDERING_FPS = 30   # Desired rendering FPS
RENDERING_BASE_FPS = 60  # Base FPS for frequency calculation
PIXEL_SCALE = 255
PIXEL_SCALE_FACTOR = int(32/WORLD_SIZE*20) # Factor to upscale pixels in OpenGL rendering

# OpenGL Configuration
OPENGL_CLEAR_COLOR_R = 0.0
OPENGL_CLEAR_COLOR_G = 0.0
OPENGL_CLEAR_COLOR_B = 0.0
OPENGL_CLEAR_COLOR_A = 1.0

# Performance Configuration
GPU_CACHE_CLEAR_INTERVAL = 10
DEVICE_TYPE = "mps"  # Preferred device type: "mps", "cuda", or "cpu" (will fallback if unavailable)

# Debug Configuration
DEBUG_PRINT_INTERVAL = 10

# CNN Training Configuration
CNN_POPULATION_SIZE = 12
CNN_MUTATION_RATE = 0.1
CNN_MUTATION_MAGNITUDE = 0.3
CNN_TRAINING_EPOCHS = 100
CNN_TRAINING_MAX_TIME = 350          # home fades by 200; late ticks only matter if food was reached
CNN_FITNESS_LAYOUTS = 1              # layouts per genome (keep 1: a single fixed seed for the whole run)
CNN_FITNESS_LAYOUT_SEED = 42         # constant map-5 layout seed for all training + testing evals
CNN_FITNESS_EARLY_TERMINATION_THRESHOLD = 0.1
TRAIN_WORLD_SIZE = 48                # smaller grid for faster MPS evals (viewer still uses WORLD_SIZE)
# Patch ring scaled from the 72-world defaults onto TRAIN_WORLD_SIZE
TRAIN_PATCH_HOME_CLEARANCE = max(2, round(PATCH_HOME_CLEARANCE * TRAIN_WORLD_SIZE / WORLD_SIZE))
TRAIN_PATCH_MAX_DISTANCE = max(
    TRAIN_PATCH_HOME_CLEARANCE + 1,
    round(PATCH_MAX_DISTANCE * TRAIN_WORLD_SIZE / WORLD_SIZE),
)
TRAIN_HEADLESS = True
TRAIN_WORKER_COUNT = None
TRAIN_WORKER_MAX_TASKS = 8
