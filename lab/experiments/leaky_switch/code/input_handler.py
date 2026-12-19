class InputHandler:
    """Handles keyboard input documentation for the OpenGL viewer."""

    def __init__(self, renderer):
        self.renderer = renderer
        self.quit_requested = False

    def handle_input(self, key=None):
        return not self.quit_requested

    def print_controls(self):
        print("Wave transistor on Excitable Media — OpenGL Viewer")
        print("Controls:")
        print("  ESC - Quit")
        print("  'q' - Toggle shared excitable wave u (cyan)")
        print("  'w' - Toggle port P readout highlight (magenta)")
        print("  't' - Toggle threshold theta (blue = low / easy to fire, white = 0.50, red = high)")
        print("  'h' - Toggle modulation caused by the waves (vs. no input): orange = closed, blue = opened")
        print("  'c' - Toggle conduction: where a wave can actually go (colour = travel direction, white = open, dark = blocked)")
        print("  'r' - Restart the episode")
        print("  'n' - New random layout (like training)   'f' - back to the fixed layout")
        print("  Default layout: A (signal) has a straight wire to P at the centre; B (gate) sits beside it")
        print("  Input A / B toggles - Pulse that bit at the start of the episode")
        print("  White outline - P, the output; violet outline - S, the sink (A goes there when B fires)")
        print("  LOAD RANDOM - Initialize a random WaveguideRouter")
        print("  TRAIN / NEW JOB - Launch WaveguideRouter BPTT training job")
        print("  WATCH - Follow live best checkpoints while training")
        print("  SAVE - Store current model in library")
        print("  Up/Down + Enter - Browse and load checkpoints")
