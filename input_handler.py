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
        print("  'q' - Toggle hidden channel colors")
        print("  'd' - Toggle disturbance trail")
        print("  'g' - Toggle gradient highlight")
        print("  '+' / '-' - Add or remove one cargo")
        print("  Cargo/frame - Click the number and type a value, Enter")
        print("  Click a lattice cell - Add a dest, or remove one")
        print("  Restart - Reset cargo and the field, keep dests")
        print("  'r' - Reload simulation")
        print("  Ctrl+C - Force quit")
        print("  Click on the window to focus for keyboard input")
        print("  Gold circle=cargo  Cyan ring=source  Magenta ring=dest")
