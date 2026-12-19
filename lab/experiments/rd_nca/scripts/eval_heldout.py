"""Held-out evaluation with this experiment's code (rd_nca.evaluate): the trained NCA against the medium
alone, the untrained NCA and an oracle told the disc, on 1,024 fresh episodes."""
import os
import sys

sys.path.insert(0, os.environ.get("LAB_CODE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code")))
from rd_nca.evaluate import main  # noqa: E402

main()
