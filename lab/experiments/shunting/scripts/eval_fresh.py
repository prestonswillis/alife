"""This experiment's fresh test: each code version's own scripts/eval_fresh.py, except v21_grossberg's, whose
original can't test a model without a run CA (scripts/eval_fresh_v21.py is its fixed copy)."""
import os
import runpy
import sys

code = os.environ["LAB_CODE"]
here = os.path.dirname(os.path.abspath(__file__))
target = (os.path.join(here, "eval_fresh_v21.py") if os.path.basename(code) == "v21_grossberg"
          else os.path.join(code, "scripts", "eval_fresh.py"))
sys.argv[0] = target
runpy.run_path(target, run_name="__main__")
