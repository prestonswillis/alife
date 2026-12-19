"""The switch's tests import its working code (src/) the way main.py does: src/ on the path."""
import os
import sys

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC not in sys.path:
    sys.path.insert(0, SRC)
