#!/usr/bin/env python3
"""Sync cargo-lattice-train.canvas.tsx from the live --train-rl terminal log."""
from __future__ import annotations

import re
import time
from pathlib import Path

TERM = Path(
    "/Users/preston/.cursor/projects/Users-preston-Desktop-Research/terminals/994575.txt"
)
CANVAS = Path(
    "/Users/preston/.cursor/projects/Users-preston-Desktop-Research/canvases/cargo-lattice-train.canvas.tsx"
)
DATA = Path("/Users/preston/Desktop/Research/data")
EP_RE = re.compile(
    r"Ep (\d+)/2000: return=([-\d.]+) bestRet=([-\d.]+) "
    r"deposits=(\d+) greedyDeps=(\d+) "
    r"(?:greedyPads=(\d+)/\d+ )?"
    r"(?:padHits=\d+ )?"
    r"(?:orbitR=([-\d.]+) )?"
    r"meanRMSD=([-\d.]+) "
    r"T=([-\d.]+) (upd|skip)"
)
RUN_RE = re.compile(r"cnn_rl_([0-9a-f]+)_")
DONE_MARKERS = ("RL training completed!", "exit_code:")


def parse(log: str):
    rows = []
    for m in EP_RE.finditer(log):
        rows.append(
            {
                "ep": int(m.group(1)),
                "ret": float(m.group(2)),
                "bestRet": float(m.group(3)),
                "deposits": int(m.group(4)),
                "greedyDeps": int(m.group(5)),
                "greedyPads": int(m.group(6)) if m.group(6) is not None else -1,
                "orbitR": float(m.group(7)) if m.group(7) is not None else -1.0,
                "meanRmsd": float(m.group(8)),
                "T": float(m.group(9)),
                "updated": m.group(10) == "upd",
            }
        )
    rid = "pending"
    for m in RUN_RE.finditer(log):
        rid = m.group(1)
    if rid == "pending":
        pts = sorted(DATA.glob("cnn_rl_*.pt"))
        if pts:
            m2 = RUN_RE.search(pts[-1].name)
            if m2:
                rid = m2.group(1)
    done = False
    if re.search(r"^exit_code:", log, re.M):
        done = True
    elif "RL training completed!" in log:
        done = True
    return rows, rid, done


def _num(x: float) -> str:
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return s if s else "0"


def fmt_hist(rows):
    lines = ["["]
    for r in rows:
        lines.append(
            "  { ep: %d, ret: %s, bestRet: %s, deposits: %d, greedyDeps: %d, "
            "meanRmsd: %s, T: %s, updated: %s },"
            % (
                r["ep"],
                _num(r["ret"]),
                _num(r["bestRet"]),
                r["deposits"],
                r["greedyDeps"],
                _num(r["meanRmsd"]),
                _num(r["T"]),
                "true" if r["updated"] else "false",
            )
        )
    lines.append("];")
    return "\n".join(lines)


def patch(rows, rid, done):
    if not rows:
        return False
    text = CANVAS.read_text()
    last = rows[-1]
    best = max(r["bestRet"] for r in rows)
    status = "done" if done else "running"
    gp = last.get("greedyPads", -1)
    orb = last.get("orbitR", -1.0)
    notes = (
        "Best = all-time high-water. greedyPads = #pads with >=1 greedy deposit. "
        f"ep{last['ep']} sampleRet={_num(last['ret'])} sampleDep={last['deposits']} "
        f"greedyDep={last['greedyDeps']} greedyPads={gp} orbitR={_num(orb)} "
        f"T={_num(last['T'])} {'upd' if last['updated'] else 'skip'} · RUN_ID {rid}"
    )
    hist_type = (
        "const HISTORY: {\n"
        "  ep: number;\n"
        "  ret: number;\n"
        "  bestRet: number;\n"
        "  deposits: number;\n"
        "  greedyDeps: number;\n"
        "  meanRmsd: number;\n"
        "  T: number;\n"
        "  updated: boolean;\n"
        "}[] = "
    )
    repls = [
        (r'const RUN_ID = "[^"]*";', f'const RUN_ID = "{rid}";'),
        (
            r'const STATUS: "starting" \| "running" \| "done" = "[^"]*";',
            f'const STATUS: "starting" | "running" | "done" = "{status}";',
        ),
        (r"const EPISODE = \d+;", f"const EPISODE = {last['ep']};"),
        (r"const BEST_RETURN = [-\d.]+;", f"const BEST_RETURN = {_num(best)};"),
        (r"const LAST_RETURN = [-\d.]+;", f"const LAST_RETURN = {_num(last['ret'])};"),
        (
            r"const LAST_DEPOSITS = \d+;",
            f"const LAST_DEPOSITS = {last['deposits']};",
        ),
        (
            r"const LAST_GREEDY_DEPS = \d+;",
            f"const LAST_GREEDY_DEPS = {last['greedyDeps']};",
        ),
        (
            r"const LAST_MEAN_RMSD = [-\d.]+;",
            f"const LAST_MEAN_RMSD = {_num(last['meanRmsd'])};",
        ),
        (r"const LAST_T = [-\d.]+;", f"const LAST_T = {_num(last['T'])};"),
        (
            r"const LAST_UPDATED = (true|false);",
            f"const LAST_UPDATED = {'true' if last['updated'] else 'false'};",
        ),
        (
            r"const HISTORY: \{[\s\S]*?\}\[\] = \[[\s\S]*?\];",
            hist_type + fmt_hist(rows),
        ),
        (r"const NOTES =\n  \"[^\"]*\";", f'const NOTES =\n  "{notes}";'),
        (r'const NOTES = "[^\"]*";', f'const NOTES = "{notes}";'),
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
    while True:
        if not TERM.exists():
            time.sleep(5)
            continue
        log = TERM.read_text(errors="replace")
        rows, rid, done = parse(log)
        if rows and (len(rows) != last_n or done):
            if patch(rows, rid, done):
                print(
                    f"synced ep={rows[-1]['ep']} n={len(rows)} rid={rid} "
                    f"greedy={rows[-1]['greedyDeps']} upd={rows[-1]['updated']} done={done}",
                    flush=True,
                )
            last_n = len(rows)
        if done:
            print("training done; exiting sync", flush=True)
            break
        time.sleep(8)


if __name__ == "__main__":
    main()
