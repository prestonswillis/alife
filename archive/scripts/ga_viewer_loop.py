#!/usr/bin/env python3
"""Keep one OpenGL --load viewer on newest cnn_*_gen* checkpoint. Do not touch --train."""
import os
import re
import subprocess
import time
from pathlib import Path

TERM_DIR = Path("/Users/preston/.cursor/projects/Users-preston-Desktop-Research/terminals")
DATA = Path("/Users/preston/Desktop/Research/data")
VIEWER_LOG = Path("/tmp/ga_viewer_live.log")
POLL = 12
CKPT_RE = re.compile(r"cnn_(?:es_)?([0-9a-f]+)[^/]*_gen(\d+)_", re.I)


def find_train_term() -> Path | None:
    """Prefer a still-running GA --train terminal (not --train-rl) by mtime."""
    cands = []
    for p in TERM_DIR.glob("*.txt"):
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        meta = "\n".join(text.splitlines()[:20])
        if not re.search(r"^status:\s*running\b", meta, re.M):
            continue
        if re.search(r"^exit_code:", text, re.M):
            continue
        cmd_m = re.search(r"^command:\s*(.*)$", meta, re.M)
        cmd = cmd_m.group(1) if cmd_m else ""
        if "main.py --train-rl" in cmd:
            continue
        if not re.search(r"main\.py --train(?:\s|[\"']|$)", cmd):
            continue
        if (
            "Starting CNN Evolution" not in text
            and "Starting ES-HyperNEAT" not in text
            and "CPPN genome:" not in text
        ):
            if "Generation " not in text and "Evaluating population" not in text:
                continue
        cands.append((p.stat().st_mtime, p))
    if not cands:
        return None
    cands.sort(reverse=True)
    return cands[0][1]


def train_finished(text: str) -> bool:
    if "Evolution completed" in text:
        return True
    if re.search(r"^exit_code:", text, re.M):
        return True
    parts = text.split("---", 2)
    if len(parts) >= 2:
        m = re.search(r"^status:\s*(\S+)", parts[1], re.M)
        if m and m.group(1) in ("done", "succeeded", "failed", "exited"):
            return True
    return False


def newest_ckpt():
    files = (
        list(DATA.glob("cnn_*_gen*_*.pt"))
        + list(DATA.glob("cnn_es_*_gen*_*.pt"))
        + list(DATA.glob("cnn_es_*_gen*_*.pkl"))
    )
    # De-dupe paths
    # Genome sidecars (*.genome.pkl) are not loadable checkpoints; only the .pt / ES .pkl.
    files = [p for p in files if not p.name.endswith(".genome.pkl")]
    files = list({p.resolve(): p for p in files}.values())
    if not files:
        return None, -1, None
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    best = files[0]
    m = CKPT_RE.search(best.name)
    gen = int(m.group(2)) if m else -1
    run_id = m.group(1) if m else None
    return best, gen, run_id


def kill_viewers():
    # Only the OpenGL viewer (`-u main.py --load`), never `--train --load`.
    subprocess.run(
        ["pkill", "-f", "python3 -u main.py --load"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["pkill", "-f", "Python -u main.py --load"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.6)


def viewer_alive() -> bool:
    r = subprocess.run(
        ["pgrep", "-f", "python3 -u main.py --load"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if r.returncode == 0:
        return True
    r = subprocess.run(
        ["pgrep", "-f", "Python -u main.py --load"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return r.returncode == 0


def start_viewer(ckpt: Path):
    os.utime(ckpt, None)
    print(f"REFRESH ckpt={ckpt.name}", flush=True)
    with open(VIEWER_LOG, "ab") as log:
        log.write(f"\n=== load {ckpt.name} ===\n".encode())
        log.flush()
        subprocess.Popen(
            ["python3", "-u", "main.py", "--load", "--model", str(ckpt)],
            cwd="/Users/preston/Desktop/Research",
            stdout=log,
            stderr=log,
            start_new_session=True,
        )


def main():
    term = find_train_term()
    if term is None:
        print("BLOCKED no live GA --train terminal", flush=True)
        return 1

    last_gen = -1
    last_key = None  # (run_id, gen) so new run id after seed triggers refresh
    last_term = term.name
    ckpt, gen, run_id = newest_ckpt()
    if ckpt:
        kill_viewers()
        start_viewer(ckpt)
        last_gen = gen
        last_key = (run_id, gen)
        print(f"SEED attached={term.name} run={run_id} gen={last_gen} ckpt={ckpt.name}", flush=True)
    else:
        print(f"WAIT no cnn_*_gen* ckpt yet; attached={term.name}", flush=True)

    poll = 0
    while True:
        poll += 1
        term = find_train_term() or term
        if term.name != last_term:
            print(f"RETARGET {last_term} -> {term.name}", flush=True)
            last_term = term.name
        text = term.read_text(errors="replace")
        finished = train_finished(text)
        ckpt, gen, run_id = newest_ckpt()
        key = (run_id, gen) if ckpt else None
        # refresh on new gen or new run id (resume seeds new uuid; gen may restart at 1)
        if ckpt and key != last_key:
            kill_viewers()
            start_viewer(ckpt)
            last_gen = gen
            last_key = key
            print(f"UPDATED run={run_id} gen={last_gen} poll={poll}", flush=True)
        elif ckpt and last_key is not None and not viewer_alive():
            start_viewer(ckpt)
            print(f"RELAUNCH run={run_id} gen={last_gen} poll={poll}", flush=True)
        if finished:
            # If another live --train exists (resume/restart), retarget instead of exiting.
            nxt = find_train_term()
            if nxt is not None and nxt.name != term.name:
                print(f"RETARGET after finish {term.name} -> {nxt.name}", flush=True)
                term = nxt
                last_term = term.name
                continue
            ckpt, gen, run_id = newest_ckpt()
            key = (run_id, gen) if ckpt else None
            if ckpt and key != last_key:
                kill_viewers()
                start_viewer(ckpt)
                last_gen = gen
                last_key = key
            evo = "Evolution completed" in text
            m = re.search(r"^exit_code:\s*(\S+)", text, re.M)
            print(
                f"DONE attached={term.name} last_run={last_key[0] if last_key else None} "
                f"last_gen={last_gen} evo={evo} exit={m.group(1) if m else 'n/a'} polls={poll}",
                flush=True,
            )
            break
        if poll % 25 == 0:
            status_m = re.search(
                r"^status:\s*(\S+)",
                text.split("---", 2)[1] if text.count("---") >= 2 else "",
                re.M,
            )
            print(
                f"heartbeat poll={poll} term={term.name} run={run_id} last_gen={last_gen} "
                f"train={status_m.group(1) if status_m else '?'} "
                f"viewer={'up' if viewer_alive() else 'down'} "
                f"ckpt={ckpt.name if ckpt else None}",
                flush=True,
            )
        time.sleep(POLL)


if __name__ == "__main__":
    raise SystemExit(main() or 0)
