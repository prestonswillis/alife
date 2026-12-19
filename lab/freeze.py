"""Copy the code an experiment runs from one commit, byte for byte: only the files its entry points import.

    python3 lab/freeze.py <dest folder> <commit> --entry main.py [--entry scripts/eval_fresh.py ...]
                          [--sub <folder in the commit>] [--repo <path of another git repository>]
    python3 lab/freeze.py <dest folder> --copy <folder>  --entry ...   (code recovered outside git)

Starting from the entry files, follows every import (top-level or inside functions, absolute or relative) to
files of the same tree, and copies those. Nothing is rewritten. dest/FROZEN.txt names the source, each kept
file's sha256, and the files of the tree it left out (nothing imports them).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import os
import subprocess
import sys
from typing import Callable, Dict, List, Optional, Set

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _imports(src: bytes, path: str) -> List[str]:
    """Dotted module names a file imports (relative ones resolved against its own package)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    pkg = path[:-3].split("/")[:-1]
    if path.endswith("__init__.py"):
        pkg = path.split("/")[:-1]
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg[: len(pkg) - (node.level - 1)] if node.level > 1 else pkg
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            if mod:
                out.append(mod)
            out += [f"{mod}.{a.name}" if mod else a.name for a in node.names]  # `from pkg import submodule`
    return out


def closure(files: Set[str], read: Callable[[str], bytes], entries: List[str]) -> List[str]:
    keep: Set[str] = set()
    todo = [e for e in entries if e in files]
    missing = [e for e in entries if e not in files]
    if missing:
        sys.exit(f"entry not in the tree: {missing}")
    while todo:
        f = todo.pop()
        if f in keep:
            continue
        keep.add(f)
        parts = f.split("/")
        for i in range(1, len(parts)):  # a package's __init__ runs before any module in it
            init = "/".join(parts[:i]) + "/__init__.py"
            if init in files and init not in keep:
                todo.append(init)
        for mod in _imports(read(f), f):
            p = mod.replace(".", "/")
            for cand in (p + ".py", p + "/__init__.py"):
                if cand in files and cand not in keep:
                    todo.append(cand)
            # scripts/x.py doing `sys.path.insert(0, ROOT)` then `import config`: resolved from the root above
    return sorted(keep)


def freeze_src(eid: str, into: Optional[str] = None) -> str:
    """Freeze experiment eid's working code (its src/, only what experiment.json "src" "entries" import) as a code
    version of experiment `into` (default: eid itself); returns the version name. The same code gives the same
    version, so repeated launches reuse one folder."""
    import json
    import shutil
    import tempfile
    import time
    exps = os.path.join(ROOT, "lab", "experiments")
    meta = json.load(open(os.path.join(exps, eid, "experiment.json")))
    src = os.path.join(exps, eid, "src")
    entries = list((meta.get("src") or {}).get("entries") or [])
    if not os.path.isdir(src) or not entries:
        raise RuntimeError(f"experiment {eid} has no src/ with entries to freeze")
    into = into or eid
    if not os.path.isfile(os.path.join(exps, into, "experiment.json")):
        raise RuntimeError(f"no experiment {into} to freeze into")
    files = set()
    for d, dirs, fs in os.walk(src):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        files |= {os.path.relpath(os.path.join(d, f), src).replace(os.sep, "/") for f in fs if f.endswith(".py")}
    read = lambda n: open(os.path.join(src, n), "rb").read()  # noqa: E731
    keep = closure(files, read, entries)
    rows = [f"{hashlib.sha256(read(n)).hexdigest()[:16]}  {n}" for n in keep]
    version = "wt-" + hashlib.sha256("\n".join(rows).encode()).hexdigest()[:8]
    dest = os.path.join(exps, into, "versions", version)
    if os.path.isdir(dest):
        return version
    tmp = tempfile.mkdtemp(prefix="freeze_", dir=os.path.join(exps, into))
    try:
        for n in keep:
            os.makedirs(os.path.dirname(os.path.join(tmp, n)), exist_ok=True)
            with open(os.path.join(tmp, n), "wb") as f:
                f.write(read(n))
        lines = [f"frozen from lab/experiments/{eid}/src/ (working code, not necessarily committed), "
                 + time.strftime("%Y-%m-%d %H:%M"), "", "Only the files the entry points import:", "",
                 "sha256            file", *rows, "", f"entry points: {', '.join(entries)}"]
        with open(os.path.join(tmp, "FROZEN.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        try:
            os.replace(tmp, dest)
        except OSError:
            if not os.path.isdir(dest):  # not a launch beside us that froze the same code first
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return version


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dest")
    ap.add_argument("commit", nargs="?")
    ap.add_argument("--entry", action="append", default=[], help="file the experiment runs (repeat)")
    ap.add_argument("--sub", default="", help="take the files from this folder of the commit")
    ap.add_argument("--repo", default=ROOT, help="git repository holding the commit (default: this one)")
    ap.add_argument("--copy", default=None, help="instead of a commit: a folder of recovered code")
    ap.add_argument("--note", default="", help="a line for FROZEN.txt (where recovered code came from)")
    a = ap.parse_args()
    dest = os.path.abspath(a.dest)
    if os.path.exists(dest) and os.listdir(dest):
        sys.exit(f"{dest} already holds code; move it away first")
    if not a.entry:
        sys.exit("give at least one --entry")
    if a.copy:
        src_dir = os.path.abspath(a.copy)
        files = set()
        for d, dirs, fs in os.walk(src_dir):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for f in fs:
                if f.endswith(".py"):
                    files.add(os.path.relpath(os.path.join(d, f), src_dir).replace(os.sep, "/"))
        read = lambda n: open(os.path.join(src_dir, n), "rb").read()  # noqa: E731
        head = f"copied from {os.path.relpath(src_dir, ROOT)} (code recovered outside git)"
    else:
        sub = a.sub.rstrip("/") + "/" if a.sub else ""
        names = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", a.commit], cwd=a.repo, text=True).splitlines()
        files = {n[len(sub):] for n in names if n.startswith(sub) and n.endswith(".py")}
        read = lambda n: subprocess.check_output(["git", "show", f"{a.commit}:{sub}{n}"], cwd=a.repo)  # noqa: E731
        head = subprocess.check_output(["git", "log", "-1", "--format=%h %ad %s", "--date=short", a.commit],
                                       cwd=a.repo, text=True).strip()
        head = f"frozen from commit {head}" + ("" if os.path.abspath(a.repo) == ROOT else f" (repository {os.path.basename(a.repo)})")
        if sub:
            head += f", folder {sub}"
    keep = closure(files, read, a.entry)
    lines = [head] + ([a.note] if a.note else []) + ["", "Only the files the entry points import:", "",
                                                     "sha256            file"]
    for n in keep:
        data = read(n)
        path = os.path.join(dest, n)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()[:16]}  {n}")
    left = sorted(files - set(keep))
    lines += ["", f"entry points: {', '.join(a.entry)}",
              f"left out (nothing above imports them): {', '.join(left) if left else 'none'}"]
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, "FROZEN.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(keep)} files kept, {len(left)} left out -> {dest}")


if __name__ == "__main__":
    main()
