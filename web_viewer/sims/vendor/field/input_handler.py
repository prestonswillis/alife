class InputHandler:
    """Handles keyboard input and controls for OpenGL display"""

    def __init__(self, renderer):
        self.renderer = renderer
        self.quit_requested = False

    def handle_input(self, key=None):
        return not self.quit_requested

    def print_controls(self):
        print(" Cargo Lattice - OpenGL GPU Accelerated Rendering")
        print("Controls:")
        print("  ESC - Quit")
        print("  'q' - Toggle field h0 colors")
        print("  'w' - Toggle field h1 overlay")
        print("  'd' - Toggle activity |Δh| trail")
        print("  'g' - Toggle gradient highlight")
        print("  'f' - Toggle signal flux")
        print("  '+' / '-' - Add or remove one cargo")
        print("  Cargo/frame - Click the number and type a value, Enter")
        print("  Click a lattice cell - Add a dest, or remove one")
        print("  Restart - Reset cargo and the field, keep dests")
        print("  'r' - Reload simulation")
        print("  Tab - Episode reset on dest arrival")
        print("  1, 2, … - Viewer map (does not change a training job)")
        print("  SAVE - Store the viewer model in the library")
        print("  TRAIN - Pick a map, then start a job from the viewed model")
        print("  STOP - Stop the training job on the training panel")
        print("  WATCH - Follow the best of each generation while a job is running")
        print("  All runs - Click a job or session to show it on the training panel")
        print("  Ctrl+C - Force quit")
        print("  Click on the window to focus for keyboard input")
        print("  Cyan ring=anode  Magenta ring=cathode  Field is the signal")
