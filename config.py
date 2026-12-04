"""Configuration for Learned Cellular Automata with Excitable-Media Interfaces (V1.0)."""

# Lattice & Architecture (Spec Sections 2, 4, 10)
GRID_SIZE = 64
HIDDEN_DIM = 16
MLP_DIM = 64
UNROLL_STEPS = 64
PULSE_RADIUS = 1

# XOR Training Hyperparameters (Spec Section 10)
TRAINING_EPISODES = 100_000
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
EVAL_EVERY = 10
SAVE_EVERY = 25
HELDOUT_N = 32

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
