class InputHandler:
    """Handles keyboard input documentation for the OpenGL viewer."""

    def __init__(self, renderer):
        self.renderer = renderer
        self.quit_requested = False

    def handle_input(self, key=None):
        return not self.quit_requested

    def print_controls(self):
        print("Learned CA with Excitable-Media Interfaces (V1.0) — OpenGL Viewer")
        print("Controls:")
        print("  ESC - Quit")
        print("  'q' - Toggle input wave (A=cyan, B=orange)")
        print("  'w' - Toggle Output Y (magenta)")
        print("  'g' - Toggle Hidden CA activity ||h||")
        print("  'n' - Randomize A, B, and P and restart the episode")
        print("  'r' - Restart the episode")
        print("  Click lattice - Move A (left click) or B (right click)")
        print("  Input A / B toggles - Pulse that bit at the start of the episode")
        print("  White outline - P, the cell where Y is scored")
        print("  LOAD RANDOM - Initialize a random Hidden CA")
        print("  TRAIN / NEW JOB - Launch V1.0 XOR BPTT training job")
        print("  WATCH - Follow live best checkpoints while training")
        print("  SAVE - Store current model in library")
        print("  Up/Down + Enter - Browse and load checkpoints")
