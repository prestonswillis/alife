"""Held-out evaluation with this experiment's code (nca_xor.evaluate): the trained NCA and the untrained one
on 256 fresh layouts x 4 cases."""
import os
import sys

sys.path.insert(0, os.environ.get("LAB_CODE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code")))
from nca_xor.evaluate import main  # noqa: E402

main()
