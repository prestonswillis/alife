"""Short sim previews for the run graph's hover tooltip.

For a run, open its best checkpoint in the process of the experiment that owns it (lab/experiments; the main
viewer's session is untouched), play each of the experiment's views, and return every few ticks as a frame of
a PNG sprite sheet. Results are cached per checkpoint file. A run no experiment owns gets no preview.
"""
from __future__ import annotations

import base64
import glob
import io
import json
import os
import re
import threading
from collections import OrderedDict
from typing import Any, Dict, Optional

import numpy as np
import torch
from PIL import Image

from lab import host as lab
from web_viewer.runnotes import ROOT

DATA = os.path.join(ROOT, "data")
_lock = threading.Lock()
_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
# Rendered previews live on disk, so a request is just a file read, across restarts and hot reloads.
# The key is the checkpoint file (name + mtime) and what draws it: for a run an experiment owns, the hash of
# its replay and drawing files, its code version and its own experiment.json entry (lab.host.render_stamp),
# so editing wording, panels, eval scripts or buttons keeps its thumbnails. RENDER_VERSION: the rest.
DISK = os.path.join(DATA, ".cache", "previews")
RENDER_VERSION = 3  # 2: runs trained on random layouts play unseen random layouts; 3: organisms use their own renderer (red insulated cells)


def _version(ckpt: str) -> str:
    """A run owned by an experiment (lab/experiments) re-renders only when what draws its frames changes."""
    eid = lab.owner(ckpt)
    return lab.render_stamp(eid, lab.run_of(ckpt)) if eid else f"v{RENDER_VERSION}"


def _disk_path(ckpt: str) -> str:
    return os.path.join(DISK, f"{os.path.basename(ckpt)}.{int(os.path.getmtime(ckpt))}.{_version(ckpt)}.json")


def _disk_get(ckpt: str) -> Optional[Dict[str, Any]]:
    try:
        with open(_disk_path(ckpt)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _disk_put(ckpt: str, out: Dict[str, Any]) -> None:
    try:
        os.makedirs(DISK, exist_ok=True)
        tmp = _disk_path(ckpt) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f)
        os.replace(tmp, _disk_path(ckpt))
        # drop this checkpoint's stale renders (older code or file)
        for old in glob.glob(os.path.join(DISK, f"{os.path.basename(ckpt)}.*.json")):
            if old != _disk_path(ckpt):
                os.remove(old)
    except OSError:
        pass


def best_checkpoint(run: str) -> Optional[str]:
    """Highest score in the file name, then the latest gen — the rule the notes and graph use."""
    best = None
    for p in lab.checkpoints(run):
        m = lab.CKPT_NAME.match(os.path.basename(p))
        try:
            score = float(m.group(3)) if m and m.group(3) else None
        except ValueError:
            score = None
        if score is not None:
            key = (score, int(m.group(2)))
            if best is None or key > best[0]:
                best = (key, p)
    return best[1] if best else None


def preview(run: str) -> Dict[str, Any]:
    ckpt = best_checkpoint(run)
    if not ckpt:
        return {"run": run, "ok": False, "reason": "no checkpoint found for this run"}
    key = f"{ckpt}:{os.path.getmtime(ckpt)}:{_version(ckpt)}"
    hit = _cache.get(key) or _disk_get(ckpt)  # never waits behind a render
    if hit:
        _cache[key] = hit
        _cache.move_to_end(key)
        while len(_cache) > 128:
            _cache.popitem(last=False)
        return hit
    with _lock:
        hit = _cache.get(key) or _disk_get(ckpt)
        if hit:
            return hit
        out = _render(run, ckpt)
        _cache[key] = out
        if out.get("ok") or out.get("permanent"):
            _disk_put(ckpt, out)  # a load error may be transient: retry it next time instead
        return out


def _random_layout_run(run: str) -> bool:
    """Did this run train (or get tested) on random layouts? Then its preview should show unseen layouts,
    where such runs succeed or fail, not the default layout."""
    for p in glob.glob(os.path.join(DATA, "jobs", "*.json")):
        if os.path.basename(p).startswith("eval_"):
            continue
        try:
            j = json.load(open(p))
        except (OSError, ValueError):
            continue
        if j.get("run") != run:
            continue
        if j.get("layout") == "curriculum" and j.get("stage") == "fixed":
            return False  # a curriculum run that never got past its first layout
        if j.get("layout") in ("random", "curriculum"):
            return True
        try:
            head = open(p[:-5] + ".log", errors="replace").read(3000)
        except OSError:
            continue
        if re.search(r"layout=(random|curriculum)\b", head) or "randomized A/B/P" in head:
            return True
    return False


# Fixed seeds, one per case, so a preview is the same every time and each case shows a different unseen layout.
_LAYOUT_SEEDS = (7770, 7771, 7772, 7773)


def _render_lab(run: str, ckpt: str) -> Dict[str, Any]:
    """A run owned by an experiment: its own process plays each of the experiment's views (the viewer opens on
    the first), drawn by the experiment's own renderer."""
    try:
        sim = lab.open_sim(ckpt)
    except Exception as e:
        msg = str(e)
        if "RuntimeError: " in msg:  # the experiment's own reason (e.g. no surviving code replays this run)
            return {"run": run, "ok": False, "permanent": True, "reason": msg.split("RuntimeError: ", 1)[1][:240]}
        return {"run": run, "ok": False, "reason": f"couldn't load: {msg[:160]}"}
    try:
        info = sim.info
        frames, cases = [], []
        every = max(1, int(info.get("ticks") or 64) // 48)
        for v in sim.views[:4]:
            sim.reset(v.get("case"), v.get("layout"), v.get("seed"))
            start = len(frames)
            rgba, meta = sim.frame({"waves": True, "port_glow": True})
            while not sim.done():
                sim.step(every)
                rgba, meta = sim.frame({"waves": True, "port_glow": True})
                frames.append(_thumb(rgba))
            out = sim.outcome() or {}
            label = next((c.label for c in sim.cases() if c.id == v.get("case")), v.get("case"))
            cases.append({"id": v.get("case"), "label": label, "start": start, "end": len(frames),
                          "correct": out.get("correct"), "markers": meta["markers"]})
    finally:
        sim.close()
    h, w = frames[0].shape[:2]
    buf = io.BytesIO()
    Image.fromarray(np.concatenate(frames, axis=0), mode="RGB").save(buf, format="PNG", compress_level=6)
    return {
        "run": run, "ok": True, "ckpt": os.path.basename(ckpt), "w": w, "h": h, "frames": len(frames),
        "every": every, "ticks": int(info.get("ticks") or 0), "cases": cases, "family": info.get("family"),
        "fidelity": info.get("fidelity", "exact"), "layout": (sim.views[0].get("layout") if sim.views else "fixed"),
        "experiment": sim.eid,
        "sprite": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
    }


THUMB_MAX = 192  # a preview frame's largest side: a sim may draw its stage frames bigger (e.g. a 3-D view)


def _thumb(rgba: np.ndarray) -> np.ndarray:
    rgb = np.ascontiguousarray(rgba[..., :3], dtype=np.uint8)
    h, w = rgb.shape[:2]
    if max(h, w) <= THUMB_MAX:
        return rgb
    k = THUMB_MAX / max(h, w)
    return np.asarray(Image.fromarray(rgb).resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS))


def _render(run: str, ckpt: str) -> Dict[str, Any]:
    """Every case, through the run's own backend (any generation): on the default layout, or for runs trained
    on random layouts, each case on its own unseen random layout."""
    if lab.owner(ckpt):
        return _render_lab(run, ckpt)
    return {"run": run, "ok": False, "permanent": True,
            "reason": "No surviving code replays this run: no experiment in lab/experiments owns it."}

_warming = False


def warm(runs) -> None:
    """Render previews for these runs on a background thread (once at a time), so hovers are instant."""
    global _warming
    if _warming:
        return
    todo = [r for r in runs if best_checkpoint(r)]
    if not todo:
        return
    _warming = True

    def work():
        global _warming
        try:
            for r in todo:
                try:
                    preview(r)
                except Exception:
                    pass
        finally:
            _warming = False

    threading.Thread(target=work, daemon=True, name="preview-warm").start()
