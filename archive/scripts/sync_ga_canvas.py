#!/usr/bin/env python3
"""Sync cargo-ga-ternary.canvas.tsx from the live --train terminal log."""
from __future__ import annotations

import re
import time
from pathlib import Path

TERM_DIR = Path(
    "/Users/preston/.cursor/projects/Users-preston-Desktop-Research/terminals"
)
CANVAS = Path(
    "/Users/preston/.cursor/projects/Users-preston-Desktop-Research/canvases/cargo-ga-ternary.canvas.tsx"
)
DATA = Path("/Users/preston/Desktop/Research/data")

GEN_RE = re.compile(r"^Generation (\d+)/(\d+)\s*$", re.M)
CNN_RE = re.compile(
    r"^(?:CNN|ES) (\d+): fitness = ([-\d.]+)\s+\(deps=([-\d.]+) meanRMSD=([-\d.]+)\)",
    re.M,
)  # deps may be fractional (mean over pads); ES = ES-HyperNEAT
BEST_RE = re.compile(
    r"^Best fitness: ([-\d.]+)\s+\(deps=([-\d.]+) meanRMSD=([-\d.]+)\)",
    re.M,
)
SAVED_RE = re.compile(
    r"Saved model: (?:data/)?cnn_(?:es_)?([0-9a-f]+)[^/\s]*_gen(\d+)_"
)
DONE_MARKERS = ("Evolution completed!", "Training completed!")


def find_train_term() -> Path | None:
    """Prefer a still-running GA --train terminal (not --train-rl) by mtime."""
    cands = []
    for p in TERM_DIR.glob("*.txt"):
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        meta = "\n".join(text.splitlines()[:20])
        # Only live shells — aborted/succeeded priors must not steal the watcher.
        if not re.search(r"^status:\s*running\b", meta, re.M):
            continue
        if re.search(r"^exit_code:", text, re.M):
            continue
        # Require the shell command itself to be GA --train (not viewer scripts that
        # merely mention --train while launching --load).
        cmd_m = re.search(r"^command:\s*(.*)$", meta, re.M)
        cmd = cmd_m.group(1) if cmd_m else ""
        if "main.py --train-rl" in cmd:
            continue
        if not re.search(r"main\.py --train(?:\s|[\"']|$)", cmd):
            continue
        if "main.py --load" in cmd and "main.py --train" not in cmd.replace("--train-rl", ""):
            # viewer-only
            continue
        if (
            "Starting CNN Evolution" not in text
            and "Starting ES-HyperNEAT" not in text
            and "CPPN genome:" not in text
        ):
            # Wait until train has actually printed its banner (avoids empty new shells).
            if "Generation " not in text and "Evaluating population" not in text:
                continue
        cands.append((p.stat().st_mtime, p))
    if not cands:
        return None
    cands.sort(reverse=True)
    return cands[0][1]


def parse(log: str):
    """Build per-generation rows from GA train log."""
    gens = list(GEN_RE.finditer(log))
    bests = list(BEST_RE.finditer(log))
    rows = []
    # Pair each Best fitness with the preceding Generation header and CNN lines
    for bi, bm in enumerate(bests):
        best = float(bm.group(1))
        deps = float(bm.group(2))
        rmsd = float(bm.group(3))
        # generation number: last GEN_RE before this best
        gen_m = None
        for gm in gens:
            if gm.start() < bm.start():
                gen_m = gm
            else:
                break
        gen = int(gen_m.group(1)) if gen_m else bi + 1
        total = int(gen_m.group(2)) if gen_m else 100
        # CNN fitness lines between this gen header and best line
        start = gen_m.start() if gen_m else 0
        chunk = log[start:bm.start()]
        fits = [float(m.group(2)) for m in CNN_RE.finditer(chunk)]
        pop_min = min(fits) if fits else best
        pop_max = max(fits) if fits else best
        rows.append(
            {
                "gen": gen,
                "best": best,
                "deps": deps,
                "rmsd": rmsd,
                "min": pop_min,
                "max": pop_max,
                "total": total,
            }
        )
    rid = "pending"
    for m in SAVED_RE.finditer(log):
        rid = m.group(1)
    if rid == "pending":
        pts = sorted(DATA.glob("cnn_*_gen*_*.pt"), key=lambda p: p.stat().st_mtime)
        pts = [p for p in pts if "_rl_" not in p.name]
        if pts:
            m2 = re.search(r"cnn_([0-9a-f]+)_", pts[-1].name)
            if m2:
                rid = m2.group(1)
    done = any(m in log for m in DONE_MARKERS) or bool(
        re.search(r"^exit_code:", log, re.M)
    )
    return rows, rid, done


def _num(x: float) -> str:
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return s if s else "0"


def fmt_hist(rows):
    lines = ["["]
    for r in rows:
        lines.append(
            "  { gen: %d, best: %s, deps: %s, rmsd: %s, min: %s, max: %s },"
            % (
                r["gen"],
                _num(r["best"]),
                _num(r["deps"]),
                _num(r["rmsd"]),
                _num(r["min"]),
                _num(r["max"]),
            )
        )
    lines.append("];")
    return "\n".join(lines)


def patch(rows, rid, done):
    if not rows:
        return False
    text = CANVAS.read_text()
    last = rows[-1]
    best = max(r["best"] for r in rows)
    best_row = max(rows, key=lambda r: r["best"])
    best_deps = best_row["deps"]
    best_rmsd = best_row["rmsd"]
    status = "done" if done else "running"
    total = last.get("total", 100)
    notes = (
        f"ES-HyperNEAT. fitness=softmin E/W (50*deps−0.1*RMSD). gen{last['gen']} "
        f"best={_num(last['best'])} deps={_num(last['deps'])} "
        f"RMSD={_num(last['rmsd'])} pop=[{_num(last['min'])},{_num(last['max'])}] "
        f"· RUN_ID {rid}"
    )
    hist_type = (
        "const HISTORY: {\n"
        "  gen: number;\n"
        "  best: number;\n"
        "  deps: number;\n"
        "  rmsd: number;\n"
        "  min: number;\n"
        "  max: number;\n"
        "}[] = "
    )
    repls = [
        (r'const RUN_ID = "[^"]*";', f'const RUN_ID = "{rid}";'),
        (
            r'const STATUS: "starting" \| "running" \| "done" = "[^"]*";',
            f'const STATUS: "starting" | "running" | "done" = "{status}";',
        ),
        (r"const GENERATION = \d+;", f"const GENERATION = {last['gen']};"),
        (r"const TOTAL_GENERATIONS = \d+;", f"const TOTAL_GENERATIONS = {total};"),
        (r"const BEST_FITNESS = [-\d.]+;", f"const BEST_FITNESS = {_num(best)};"),
        (r"const BEST_DEPS = [-\d.]+;", f"const BEST_DEPS = {_num(best_deps)};"),
        (r"const BEST_RMSD = [-\d.]+;", f"const BEST_RMSD = {_num(best_rmsd)};"),
        (r"const POP_MIN = [-\d.]+;", f"const POP_MIN = {_num(last['min'])};"),
        (r"const POP_MAX = [-\d.]+;", f"const POP_MAX = {_num(last['max'])};"),
        (
            r"const HISTORY: \{[\s\S]*?\}\[\] =\s*\[[\s\S]*?\];",
            hist_type + fmt_hist(rows),
        ),
        (r'const NOTES =\n  "[^"]*";', f'const NOTES =\n  "{notes}";'),
        (r'const NOTES = "[^"]*";', f'const NOTES = "{notes}";'),
    ]
    new = text
    for pat, rep in repls:
        new2, n = re.subn(pat, rep, new, count=1)
        if n:
            new = new2
    if new == text:
        return False
    CANVAS.write_text(new)
    return True


def main():
    last_n = -1
    term_path = None
    last_term_name = None
    while True:
        live = find_train_term()
        if live is not None and (term_path is None or live != term_path):
            term_path = live
            last_n = -1
            if last_term_name != term_path.name:
                print(f"tracking {term_path.name}", flush=True)
                last_term_name = term_path.name
        if term_path is None or not term_path.exists():
            term_path = None
            time.sleep(5)
            continue
        # Drop aborted/finished shells and wait for a live --train.
        meta = "\n".join(term_path.read_text(errors="replace").splitlines()[:20])
        if not re.search(r"^status:\s*running\b", meta, re.M):
            term_path = None
            last_n = -1
            time.sleep(3)
            continue
        log = term_path.read_text(errors="replace")
        rows, rid, done = parse(log)
        if rows and (len(rows) != last_n or done):
            if patch(rows, rid, done):
                print(
                    f"synced gen={rows[-1]['gen']} n={len(rows)} rid={rid} "
                    f"best={rows[-1]['best']:.4f} done={done} term={term_path.name}",
                    flush=True,
                )
            last_n = len(rows)
        if done:
            # Prefer attaching to a newer live train over exiting on an old log.
            nxt = find_train_term()
            if nxt is not None and nxt != term_path:
                term_path = nxt
                last_n = -1
                print(f"prior run done; switching to {term_path.name}", flush=True)
                continue
            print("training done; exiting sync", flush=True)
            break
        time.sleep(3)


if __name__ == "__main__":
    main()
