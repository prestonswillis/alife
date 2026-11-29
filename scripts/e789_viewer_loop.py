#!/usr/bin/env python3
"""Keep one OpenGL --load viewer on newest cnn_e789_gen* checkpoint. Do not touch --train."""
import os
import re
import subprocess
import time
from pathlib import Path

TERM = Path("/Users/preston/.cursor/projects/Users-preston-Desktop-Research/terminals/994594.txt")
DATA = Path("/Users/preston/Desktop/Research/data")
VIEWER_LOG = Path("/tmp/e789_viewer.log")
POLL = 12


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


def newest_e789():
    files = list(DATA.glob("cnn_e789_gen*_*.pt"))
    if not files:
        return None, -1
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    best = files[0]
    m = re.search(r"_gen(\d+)_", best.name)
    gen = int(m.group(1)) if m else -1
    return best, gen


def kill_viewers():
    subprocess.run(
        ["pkill", "-f", "Python.*main.py --load"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["pkill", "-f", "python3 main.py --load"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.6)


def viewer_alive() -> bool:
    r = subprocess.run(
        ["pgrep", "-f", "main.py --load"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return r.returncode == 0


def start_viewer(ckpt: Path):
    os.utime(ckpt, None)
    print(f"REFRESH gen ckpt={ckpt.name}", flush=True)
    with open(VIEWER_LOG, "ab") as log:
        log.write(f"\n=== load {ckpt.name} ===\n".encode())
        log.flush()
        subprocess.Popen(
            ["python3", "-u", "main.py", "--load"],
            cwd="/Users/preston/Desktop/Research",
            stdout=log,
            stderr=log,
            start_new_session=True,
        )


def main():
    last_gen = -1
    ckpt, gen = newest_e789()
    if ckpt:
        kill_viewers()
        start_viewer(ckpt)
        last_gen = gen
        print(f"SEED gen={last_gen} ckpt={ckpt.name}", flush=True)
    else:
        print("WAIT no e789 ckpt yet", flush=True)

    poll = 0
    while True:
        poll += 1
        text = TERM.read_text(errors="replace")
        finished = train_finished(text)
        ckpt, gen = newest_e789()
        if ckpt and gen > last_gen:
            kill_viewers()
            start_viewer(ckpt)
            last_gen = gen
            print(f"UPDATED last_gen={last_gen} poll={poll}", flush=True)
        elif ckpt and last_gen >= 0 and not viewer_alive():
            # viewer crashed; relaunch same gen
            start_viewer(ckpt)
            print(f"RELAUNCH gen={last_gen} poll={poll}", flush=True)
        if finished:
            ckpt, gen = newest_e789()
            if ckpt and gen > last_gen:
                kill_viewers()
                start_viewer(ckpt)
                last_gen = gen
            evo = "Evolution completed" in text
            m = re.search(r"^exit_code:\s*(\S+)", text, re.M)
            print(
                f"DONE last_gen={last_gen} evo={evo} exit={m.group(1) if m else 'n/a'} polls={poll}",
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
                f"heartbeat poll={poll} last_gen={last_gen} "
                f"train={status_m.group(1) if status_m else '?'} "
                f"viewer={'up' if viewer_alive() else 'down'} "
                f"ckpt={ckpt.name if ckpt else None}",
                flush=True,
            )
        time.sleep(POLL)


if __name__ == "__main__":
    main()
