"""What one of this experiment's runs is, for the viewer: its tags (layout, medium, channels) and its settings
(the Configuration pane, and what the Explorer compares between runs).

Shared by every experiment (lab/kit/). experiment.py's run_facts and run_config call it with this experiment's
own rule: which medium its checkpoints hold (MEDIUM) and how its checkpoints are named (PREFIX). Everything here
reads the files its runs' code wrote: the checkpoint's saved spec, the job file, the training log's header and
the run's notes.
"""
from __future__ import annotations

import glob
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # this is lab/kit/


def _job(job_path: Optional[str]) -> Dict[str, Any]:
    try:
        with open(job_path, encoding="utf-8") as f:
            return json.load(f) or {}
    except (OSError, ValueError, TypeError):
        return {}


def _log(job_path: Optional[str]) -> Optional[str]:
    log = os.path.splitext(job_path)[0] + ".log" if job_path else None
    return log if log and os.path.isfile(log) else None


# ---------------------------------------------------------------- tags

def _medium(blob: Any, medium: str) -> Dict[str, Any]:
    """The medium this experiment's checkpoint holds, and how many channels it has."""
    if not isinstance(blob, dict) or medium == "none":
        return {}
    if medium == "field" and "conv2.weight" in blob:  # the analog adder's field
        return {"medium": "field", "channels": int(blob["conv2.weight"].shape[0])}
    if medium == "excitable" and any(k in blob for k in ("_excitable_mux", "_excitable_xor", "_learned_ca_excitable")):
        return {"medium": "excitable", "channels": 1}  # one wave field the inputs share
    if medium == "router" and "_waveguide_router" in blob:
        sp = blob.get("spec") or {}
        resistive = float(sp.get("event_threshold", 0.5)) < 0.2  # resistive runs read events at 0.05, excitable at 0.5
        name = ("resistive, scalar" if sp.get("scalar_g") else "resistive") if resistive else "excitable"
        if sp.get("n_run_channels") == 1:  # the Grossberg medium: A and B on one channel
            ch = 1
        # (b_shared, v17/v18: B rides on A's learned wires but in its own wave channel, so it counts here)
        elif sp.get("channels"):
            ch = len(sp["channels"])
        else:
            ch = 1  # the early routers and modulators: A's and B's pulses on one shared channel
        return {"medium": name, "channels": ch}
    return {}


def _layout(run: str, job: Dict[str, Any], job_path: Optional[str]) -> Optional[str]:
    lay = job.get("layout")
    if not lay:
        try:
            m = re.search(r"^\|\s*layout\s*\|\s*`?([\w=. -]+?)`?\s*\|",
                          open(os.path.join(ROOT, "data", "runs", f"{run}.md")).read(), re.M)
            lay = m.group(1) if m else None
        except OSError:
            lay = None
    if not lay and job_path:
        try:
            head = open(job_path[:-5] + ".log", errors="replace").read(3000)
            m = re.search(r"layout=(\w+)", head)
            lay = m.group(1) if m else None
        except OSError:
            lay = None
    if not lay and job.get("kind") == "xor":
        # the V1 XOR trainer recorded no layout but placed A, B and P at random in every batch
        return "random"
    if not lay:
        return None
    lay = lay.lower()
    if lay.startswith(("curriculum", "mixed")):
        # one layout first (or a mix moving to random), then random ones: tested on random layouts, unless it
        # never left the first one
        return "fixed" if job.get("stage") == "fixed" else "random"
    if lay.startswith("jitter"):
        return "jittered"
    return "random" if lay.startswith("random") else "fixed" if lay.startswith("fixed") else None


def facts(run: str, job_path: Optional[str], ckpt: Optional[str], medium: str) -> Dict[str, Any]:
    """{layout, medium, channels}: layout fixed / random / jittered, medium as the Explorer tags it."""
    job = _job(job_path)
    out: Dict[str, Any] = {"layout": _layout(run, job, job_path), "medium": None, "channels": None}
    if ckpt and medium != "none":
        try:
            import torch
            got = _medium(torch.load(ckpt, map_location="cpu", weights_only=False), medium)
        except Exception:  # an unreadable checkpoint just gets no medium tags
            got = {}
        out.update({k: got.get(k) for k in ("medium", "channels")})
    # a medium run with no recorded layout ran on the one built-in layout
    if out["layout"] is None and out["medium"] in ("excitable", "resistive", "resistive, scalar", "field"):
        out["layout"] = "fixed"
    return out


# ---------------------------------------------------------------- settings

_RUN_KEYS = ("layout", "curriculum", "grid", "steps", "device")  # header keys shown under Run; the rest in Training
_LABELS = {
    "hidden": "hidden dim", "warmup": "warmup ticks", "route": "route ticks", "lr": "learning rate",
    "fn_weight": "FN weight", "train_cases": "train cases", "default_g": "default g", "a_init_g": "A init g",
    "lean": "lean", "sharpness": "sharpness", "gradients": "gradients",
}
# Header keys that repeat a spec field are shown once, under Model.
_IN_SPEC = {"hidden": "hidden_dim", "warmup": "warmup_steps", "route": "route_steps",
            "default_g": "default_g", "a_init_g": "a_init_g", "sharpness": "final_sharpness"}
# What the Explorer compares between runs: the table's rows (less these) plus the header's key=value settings.
_SKIP_KEYS = {"run", "warm start", "device", "held-out test", "steps", "gene code"}
_RESULT_KEYS = {"acc", "bce", "cases", "cov", "bal", "balanced", "gate", "alpha", "lat", "lag", "route", "mse",
                "silent", "score", "stage", "gap", "pool", "maxt", "lambda", "peak", "train_bal", "loss_value",
                "gene_code", "start", "rb", "p", "s", "layouts", "on", "off"}
_ALIASES = {"lr": "learning rate", "fn_weight": "fn weight", "train_cases": "train cases", "default_g": "default g",
            "a_init_g": "a init g", "hidden": "hidden dim", "warmup": "warmup steps", "route": "route steps"}
_HEAD_RX = re.compile(r"(?<![\w.])([a-z][a-z_]*)=(\[[^\]]*\]|[^\s,]+)")


def _read_log_header(path: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"kv": [], "model": None, "warm": None, "heldout": None}
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [next(f, "") for _ in range(12)]
    for line in lines:
        line = line.strip()
        m = re.match(r"Warm-starting \w+ from (.+)$", line)
        if m:
            out["warm"] = os.path.basename(m.group(1))
        m = re.match(r"Held-out .*?: (\d+) episodes", line)
        if m:
            out["heldout"] = f"{m.group(1)} episodes, random layouts"
        m = re.match(r"Wave \w+ \S+: (.*)$", line)
        if m and not out["kv"]:
            parts = re.split(r"\s(?=[\w-]+=)", m.group(1))
            out["model"] = parts[0].strip()
            for p in parts[1:]:
                k, _, v = p.partition("=")
                out["kv"].append((k, v.strip()))
    return out


def _header_settings(path: str) -> Dict[str, str]:
    """key=value settings of the log's settings line (not "Start acc=…" / "Step 1 …" result lines)."""
    with open(path, errors="replace") as f:
        lines = [next(f, "") for _ in range(6)]
    head = " ".join(l for l in lines if "grid=" in l or "steps=" in l)
    head = head.split(" Held-out")[0]
    out: Dict[str, str] = {}
    for k, v in _HEAD_RX.findall(head):
        k = _ALIASES.get(k, k.replace("_", " "))
        if k.replace(" ", "_") in _RESULT_KEYS or k in _RESULT_KEYS or k in ("steps", "device", "arch"):
            continue
        out.setdefault(k, v)
    return out


def _read_spec(path: str) -> Dict[str, Any]:
    import torch

    blob = torch.load(path, map_location="cpu", weights_only=False)
    spec = blob.get("spec") if isinstance(blob, dict) else None
    return {"spec": dict(spec) if isinstance(spec, dict) else {}, "gene": blob.get("gene_code"),
            "version": blob.get("version")}


def _newest_ckpt(data: str, run: str, prefix: Optional[str]) -> Optional[str]:
    if not prefix:
        return None
    best, best_gen = None, -1
    for p in glob.glob(os.path.join(data, f"{prefix}{run}_gen*.pt")):
        m = re.search(r"_gen(\d+)", os.path.basename(p))
        if m and int(m.group(1)) > best_gen:
            best, best_gen = p, int(m.group(1))
    return best


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return " ".join(map(str, v))
    return str(v)


def config(run: str, job_path: Optional[str], data: str, prefix: Optional[str]) -> Dict[str, Any]:
    """{sections: [{name, rows: [[label, value]]}], settings: {label: value}} for the Configuration pane and the
    Explorer's comparison of runs."""
    job = _job(job_path)
    log = _log(job_path)
    header = None
    if log:
        try:
            header = _read_log_header(log)
        except Exception:  # noqa: BLE001 - unreadable log: show what we have
            header = None
    ckpt = _newest_ckpt(data, run, prefix)
    model = None
    if ckpt:
        try:
            model = _read_spec(ckpt)
        except Exception:  # noqa: BLE001
            model = {}

    kv = dict(header["kv"]) if header and "kv" in header else {}
    run_rows: List[Tuple[str, str]] = [("run", run)]
    if job.get("logic"):
        run_rows.append(("task", str(job["logic"])))
    source = (header or {}).get("warm") or job.get("source")
    run_rows.append(("warm start", source or "fresh"))
    for k in _RUN_KEYS:
        if k in kv:
            run_rows.append((k, kv[k]))
        elif k == "layout" and job.get("layout"):
            run_rows.append(("layout", str(job["layout"])))
        elif k == "steps" and job.get("total"):
            run_rows.append(("steps", str(job["total"])))
    if (header or {}).get("heldout"):
        run_rows.append(("held-out test", header["heldout"]))

    spec = (model or {}).get("spec") or {}
    train_rows = [(_LABELS.get(k, k.replace("_", " ")), v) for k, v in kv.items()
                  if k not in _RUN_KEYS and _IN_SPEC.get(k) not in spec]
    if not kv and not spec:  # no log, no checkpoint: fall back to what the status file recorded
        train_rows = [(_LABELS.get(k, k), _fmt(job[k])) for k in ("default_g", "a_init_g") if k in job]

    model_rows: List[Tuple[str, str]] = []
    if header and header.get("model"):
        model_rows.append(("model", header["model"]))
    if model and "spec" in model:
        for k, v in model["spec"].items():
            if k == "task" or (k == "arch" and model_rows):
                continue  # task is under Run; arch is already in the model line
            model_rows.append((k.replace("_", " "), _fmt(v)))
        if model.get("gene"):
            model_rows.append(("gene code", str(model["gene"])))

    sections = [{"name": "Run", "rows": run_rows}]
    if train_rows:
        sections.append({"name": "Training", "rows": train_rows})
    if model_rows:
        sections.append({"name": "Model" + (f" · gen {re.search(r'_gen(\d+)', ckpt).group(1)}" if ckpt else ""),
                         "rows": model_rows})

    settings: Dict[str, str] = {}
    for sec in sections:
        for k, v in sec["rows"]:
            if k not in _SKIP_KEYS:
                settings[k] = str(v)
    if log:
        try:
            for k, v in _header_settings(log).items():
                settings.setdefault(k, v)
        except OSError:
            pass
    return {"sections": [{"name": s["name"], "rows": [list(r) for r in s["rows"]]} for s in sections],
            "settings": settings}
