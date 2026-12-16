"""Freeze each model generation's original code into web_viewer/sims/vendor/<id>/.

Every generation of runs was trained by code that later commits changed or removed. To simulate any
past run with the physics it was trained on, the viewer loads that generation's code from a frozen
copy instead of the live repo. This script extracts those copies from git.

Each snapshot becomes its own Python package (web_viewer.sims.vendor.<id>), so generations never
collide (they all used the same module names: config, main, excitable_ca, ...). The only change made
to the original files: imports of sibling modules are rewritten to relative imports so they resolve
inside the snapshot. Everything else is byte-for-byte the committed code.

Usage: python3 scripts/vendor_snapshots.py [id ...]
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDOR = os.path.join(ROOT, "web_viewer", "sims", "vendor")

PKG = ["excitable_ca/__init__.py", "excitable_ca/media.py", "excitable_ca/model.py"]
ROOT_MODS = ["config.py", "gpu_handler.py", "logger.py", "input_handler.py", "Grapher.py", "oriented_conv.py",
             "es_hyperneat.py", "pureples/__init__.py", "pureples/es_hyperneat/__init__.py",
             "pureples/es_hyperneat/es_hyperneat.py", "pureples/hyperneat/__init__.py",
             "pureples/hyperneat/hyperneat.py", "pureples/shared/__init__.py", "pureples/shared/substrate.py",
             "pureples/shared/visualize.py", "pureples/shared/create_cppn.py", "pureples/shared/gym_runner.py",
             "pureples/shared/test_cartpole.py"]

# The organism code before the cargo task: one monolithic main.py and its helpers.
ORG = ["main.py", "config.py", "gpu_handler.py", "logger.py", "input_handler.py", "Grapher.py", "oriented_conv.py"]
ORG_SPLIT = ORG[:-1] + ["cnn.py", "entropy.py", "environment.py", "evolution.py", "model_io.py", "organism.py",
                        "physics.py", "renderer.py", "runtime.py", "seeding.py", "simulation.py", "oriented_conv.py"]

# id: (commit, files, what it covers[, subfolder the files were in])
SNAPSHOTS = {
    # each of these replays its runs' saved scores exactly (checked against the score in the file name)
    "org_gpu": ("7b2bef6", ORG, "Dec 2025 GPU organism: a CPPN-written CNN shares energy and grows cells",
                "Optimized/"),
    "org_polished": ("9c5692a", ORG, "Dec 2025 polished organism (insulating CPPN-CNN)"),
    "org_advanced": ("ed216f6", ORG, "June 2026 organism with oriented convolutions ('most advanced')"),
    "org_spectral": ("2a9d967", ORG_SPLIT, "June 2026 spectral-resonance organism (split into modules)"),
    "org_first": ("970b2a7", ORG, "Dec 2025 first saved GPU organism (32x32 world)", "Optimized/"),
    "org_insulation": ("c1e5107", ORG, "Dec 2025 organism, the commit that added insulation (approximate replay)", "Optimized/"),
    "org_updates": ("b5a98af", ORG, "Dec 2025 organism with an 18-input CNN (72x72 world)", "Optimized/"),
    "org_signals": ("ffb099a", ORG, "May 2026 organism whose cells pass one on/off signal to offspring"),
    "org_400": ("0d2be8b", ORG, "May 2026 organism scored over 400 ticks, harsher decay"),
    "org_400b": ("da6f0a2", ORG, "June 2026 organism over 400 ticks, decay 0.05"),
    # these replay their runs approximately: the code that trained them was edited before it was committed,
    # so they use the commit that saved them, or the closest one that loads them (see each run's notes)
    "org_neworg": ("8bac980", ORG, "May 2026 'new org' organism (approximate replay)"),
    "org_selforg": ("0af7a28", ORG, "June 2026 'self-organizing' organism"),
    "cargo": ("fcd27be", ["main.py"] + ROOT_MODS,
              "CNN-ES cargo routing on the HyperNEAT field (pre-V1)"),
    "field": ("2ff5b95", ["main.py", "excitable.py"] + ROOT_MODS,
              "continuous field adder (pre-V1)"),
    "mux": ("e65e91f", ["config.py", "excitable.py", "excitable_mux.py", "excitable_task.py", "excitable_train.py"],
            "excitable packet multiplexer (pre-V1)"),
    "v1_xor": ("c911c2d", PKG + ["excitable_ca/training.py"],
               "V1.0 learned CA with excitable-media interfaces (XOR)"),
    "v13_switch": ("38d24db", PKG + ["excitable_ca/routing.py"],
                   "V2.0 wave switch, config + run CA with sink (v13)"),
    "v17_shared": ("b7e85e5", PKG + ["excitable_ca/routing.py"],
                   "V3 variant: shared B channel (v17)"),
    "v17_bistable": ("9ab59b1", PKG + ["excitable_ca/routing.py"],
                     "V3 variant: bistable n = 2 medium on v17"),
    # 361a's score reproduces only with this stash (scalar-bistable-ramp WIP), not df5b8d4 or the branch head.
    "v14_xor": ("842394a", PKG + ["excitable_ca/routing.py"],
                "V3 medium with a three-input XOR task (A signal; B, C controls)"),
    "v14_subcritical": ("4fd5545", PKG + ["excitable_ca/routing.py"],
                        "V3 medium with a subcritical B channel (b_g)"),
    "v18_scalar": ("829455d", PKG + ["excitable_ca/routing.py"],
                   "V3 variant: scalar conductance (v18)"),
    "quantum_2026": ("da6f0a2", ["config.py", "device.py", "physics.py", "checkpoint.py"],
                     "Quantum coevolution: two bosonic modes whose Hamiltonians evolve toward a target entanglement",
                     "quantum/"),
    "quantum2_2026": ("bb12f06", ["config.py", "hamiltonian.py", "dynamics.py", "dissipation.py", "fitness.py",
                                  "report.py", "checkpoint.py", "evolution.py"],
                      "Quantum-2: evolved Pauli-string Hamiltonians that should hold entanglement in a band while "
                      "energy flows from a pumped B to a damped A", "quantum-2/"),
}


def git_show(commit: str, path: str) -> str | None:
    r = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def relativize(src: str, siblings: set[str], depth: int) -> str:
    """`import excitable as ex` -> `from . import excitable as ex`; `from config import *` -> `from .config import *`.
    depth = how deep the file sits in the snapshot (0 = top level), so the dots reach the snapshot root."""
    dots = "." * (depth + 1)

    def imp(m):
        indent, names = m.group(1), m.group(2)
        parts = [p.strip() for p in names.split(",")]
        if not all(p.split(" as ")[0].strip().split(".")[0] in siblings for p in parts):
            return m.group(0)
        return "\n".join(f"{indent}from {dots} import {p}" for p in parts)

    def frm(m):
        indent, mod, rest = m.group(1), m.group(2), m.group(3)
        if mod.split(".")[0] not in siblings:
            return m.group(0)
        return f"{indent}from {dots}{mod} import{rest}"

    src = re.sub(r"(?m)^([ \t]*)import ([A-Za-z_][\w.]*(?: as \w+)?(?:\s*,\s*[A-Za-z_][\w.]*(?: as \w+)?)*)[ \t]*$", imp, src)
    src = re.sub(r"(?m)^([ \t]*)from ([A-Za-z_][\w.]*) import(.*)$", frm, src)
    return src


def vendor(sid: str) -> None:
    commit, files, about, *rest = SNAPSHOTS[sid]
    prefix = rest[0] if rest else ""  # the code lived in a subfolder then (e.g. Optimized/): freeze it at the top
    out = os.path.join(VENDOR, sid)
    got = {}
    for f in files:
        txt = git_show(commit, prefix + f)
        if txt is not None:
            if prefix:  # the folder imported itself by name (`from quantum.config import x`): a sibling import
                txt = re.sub(rf"(?m)^([ \t]*from ){re.escape(prefix.rstrip('/'))}\.", r"\1", txt)
            got[f] = txt
    siblings = {f.split("/")[0].removesuffix(".py") for f in got}
    for f, txt in got.items():
        dest = os.path.join(out, f)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if f.endswith(".py") and not f.startswith("excitable_ca/"):  # the package already uses relative imports
            txt = relativize(txt, siblings, f.count("/"))
        with open(dest, "w") as fh:
            fh.write(txt)
    # every directory is a package
    for d, _, _ in os.walk(out):
        init = os.path.join(d, "__init__.py")
        if not os.path.exists(init):
            open(init, "w").close()
    subject = subprocess.run(["git", "log", "-1", "--format=%h %ad %s", "--date=short", commit], cwd=ROOT,
                             capture_output=True, text=True).stdout.strip()
    with open(os.path.join(out, "SNAPSHOT.txt"), "w") as fh:
        fh.write(f"{about}\nfrozen from commit {subject}\nfiles: {', '.join(sorted(got))}\n"
                 "Only sibling imports were rewritten to relative imports; see scripts/vendor_snapshots.py.\n")
    print(f"{sid:14} {commit}  {len(got)} files")


if __name__ == "__main__":
    os.makedirs(VENDOR, exist_ok=True)
    open(os.path.join(VENDOR, "__init__.py"), "a").close()
    for sid in (sys.argv[1:] or SNAPSHOTS):
        vendor(sid)
