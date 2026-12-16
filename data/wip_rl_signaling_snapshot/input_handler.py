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
        print("  'r' - Reload simulation")
        print("  Ctrl+C - Force quit")
        print("  Click on the window to focus for keyboard input")
        print("  Yellow=cargo  Cyan=source  Magenta=dest")
