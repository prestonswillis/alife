"""Lineage graph of every past run: nodes (with a description from the run's notes) and warm-start edges."""
from __future__ import annotations

import glob
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from web_viewer import evals, preview, runconfig, runfacts
from web_viewer.runnotes import ROOT, notes_path

JOBS = os.path.join(ROOT, "data", "jobs")
AREAS = os.path.join(ROOT, "data", "areas")  # planned areas: one JSON per idea, written by the /whatif skill
_cache: Dict[str, Any] = {"key": None, "graph": None}

# Warm-start sources name the parent run in a few different ways across the project's history.
_PARENT_RES = [
    re.compile(r"route_([0-9a-f]{4})_gen"),
    re.compile(r"cnn_(?:field|es)_([0-9a-f]{4})_gen"),
    re.compile(r"cnn_([0-9a-f]{4})_gen"),  # the organism runs (2025–2026)
    re.compile(r"\bresume ([0-9a-f]{4})\b"),
    re.compile(r"^([0-9a-f]{4})_fixed"),
]


def _parent(source: Optional[str]) -> Optional[str]:
    s = os.path.basename(str(source or ""))
    for rx in _PARENT_RES:
        m = rx.search(s) or rx.search(str(source or ""))
        if m:
            return m.group(1)
    return None


def _from_notes(run: str) -> Dict[str, Optional[str]]:
    """Title, one-sentence description and family from data/runs/<run>.md (None when absent)."""
    path = notes_path(run)
    if not os.path.isfile(path):
        return {"title": None, "description": None, "family": None, "name": None}
    text = open(path, encoding="utf-8", errors="replace").read()
    title = None
    m = re.search(r"^#\s+Run\s+\S+\s+[—-]\s+(.+)$", text, re.M)
    if m:
        title = m.group(1).strip()
    desc = None
    m = re.search(r"\*\*Verdict:\*\*\s*(.+?)(?:\n\s*\n|$)", text, re.S)
    if m:
        v = re.sub(r"\s+", " ", re.sub(r"[`*]", "", m.group(1))).strip()
        # first sentence (don't split on decimals like 0.992 or abbreviations like "lr 1e-4.")
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", v)
        desc = parts[0] if parts else v
    fam = None
    m = re.search(r"^\|\s*family\s*\|\s*(.+?)\s*\|\s*$", text, re.M)
    if m:
        fam = m.group(1)
    m = re.search(r"^\|\s*name\s*\|\s*(.+?)\s*\|\s*$", text, re.M)
    name = m.group(1) if m else None
    return {"title": title, "description": desc, "family": fam, "name": name}


def _fresh(run: str) -> Optional[List[float]]:
    rows = [r for r in evals.list_evals(run) if r["section"] == "Held-out" and r.get("cases")]
    if not rows:
        return None
    # Prefer the eval of the run's best checkpoint (highest score in its name, then latest gen), as its notes do.
    best_gen = None
    ck = []
    for p in glob.glob(os.path.join(ROOT, "data", f"route_{run}_gen*_*.pt")):
        m = re.search(r"_gen(\d+)_([\d.]+)", os.path.basename(p))
        if m:
            ck.append((float(m.group(2)), int(m.group(1))))
    if ck:
        best_gen = max(ck)[1]
    return max(rows, key=lambda r: (r["gen"] == best_gen, r["gen"] or 0, r["n"] or 0))["cases"]


_SKIP_KEYS = {"run", "warm start", "device", "held-out test", "steps", "gene code"}
# Log-header tokens that are results, not settings.
_RESULT_KEYS = {"acc", "bce", "cases", "cov", "bal", "balanced", "gate", "alpha", "lat", "lag", "route", "mse",
                "silent", "score", "stage", "gap", "pool", "maxt", "lambda", "peak", "train_bal", "loss_value",
                "gene_code", "start", "rb", "p", "s", "layouts", "on", "off"}
_ALIASES = {"lr": "learning rate", "fn_weight": "fn weight", "train_cases": "train cases", "default_g": "default g",
            "a_init_g": "a init g", "hidden": "hidden dim", "warmup": "warmup steps", "route": "route steps"}
_HEAD_RX = re.compile(r"(?<![\w.])([a-z][a-z_]*)=(\[[^\]]*\]|[^\s,]+)")


def _config(run: str, job: Dict[str, Any]) -> Dict[str, str]:
    """Flat settings used to compare runs: the viewer's config table plus key=value tokens of the log header."""
    cfg: Dict[str, str] = {}
    try:
        c = runconfig.run_config(run, job["_path"])
        for sec in c.get("sections", []):
            for k, v in sec.get("rows", []):
                if k not in _SKIP_KEYS:
                    cfg[k] = str(v)
    except Exception:  # an old or unreadable run still gets a node, just compared on less
        pass
    log = job["_path"][:-5] + ".log"
    if os.path.isfile(log):
        with open(log, errors="replace") as f:
            lines = [next(f, "") for _ in range(6)]
        # Only the run's settings line, not "Start acc=…" / "Step 1 …" result lines.
        head = " ".join(l for l in lines if "grid=" in l or "steps=" in l)
        head = head.split(" Held-out")[0]
        for k, v in _HEAD_RX.findall(head):
            k = _ALIASES.get(k, k.replace("_", " "))
            if k.replace(" ", "_") in _RESULT_KEYS or k in _RESULT_KEYS or k in ("steps", "device", "arch"):
                continue
            if k not in cfg:
                cfg[k] = v
    for k in ("kind", "logic", "layout", "map"):
        if job.get(k) and k not in cfg:
            cfg[k] = str(job[k])
    return cfg


def _norm(v: str) -> str:
    v = re.sub(r"\s*\((warmup|optimizer)[^)]*\)", "", str(v)).strip()  # lr "(warmup 0 steps, optimizer restored)"
    return v


def _diff(a: Dict[str, str], b: Dict[str, str]) -> List[Tuple[str, Optional[str], Optional[str]]]:
    out = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k), b.get(k)
        if va is not None and vb is not None and _norm(va) == _norm(vb):
            continue
        out.append((k, va, vb))
    return out


def _short(v: Optional[str], n: int = 22) -> str:
    v = _norm(v or "")
    m = re.search(r"\(([a-z_]+_v\d+\w*)\)", v)  # "config + run CA (config_plus_run_ca_sink_v13)" -> the arch id
    if m:
        v = m.group(1)
    v = re.sub(r"config_plus_run_ca_(sink_)?", "", v)  # architecture ids: keep the distinguishing tail
    return v if len(v) <= n else v[: n - 1] + "…"


def _pair(a: str, b: str) -> Tuple[str, str]:
    """Drop the words two values share at the front, so 'class-balanced BCE' vs '… + coverage' shows the change."""
    a, b = _norm(a), _norm(b)
    wa, wb = a.split(" "), b.split(" ")
    i = 0
    while i < min(len(wa), len(wb)) - 1 and wa[i] == wb[i]:
        i += 1
    a2, b2 = " ".join(wa[i:]), " ".join(wb[i:])
    return (_short(a2 if i == 0 else "…" + a2, 14), _short(b2 if i == 0 else "…" + b2, 14))


def _label(d: List[Tuple[str, Optional[str], Optional[str]]], limit: int = 3) -> List[str]:
    # Model/medium changes first: they say most about why a run exists.
    order = {"model": 0, "task": 1, "layout": 2, "grid": 3, "loss": 4, "learning rate": 5, "batch": 6}
    shown = [t for t in d if t[2] is not None]  # a setting the new run didn't record isn't a change
    shown.sort(key=lambda t: (order.get(t[0], 10), t[0]))
    lines = []
    for k, a, b in shown[:limit]:
        if a is None:
            lines.append(f"+ {k} {_short(b, 18)}")
        else:
            x, y = _pair(a, b)
            lines.append(f"{k} {x} → {y}")
    if len(shown) > limit:
        lines.append(f"+{len(shown) - limit} more")
    if not shown:
        lines.append("same settings" if not d else "settings not logged")
    return lines


def _fallback_family(job: Dict[str, Any]) -> str:
    kind = job.get("kind")
    if kind == "route" and job.get("layout") in ("random", "curriculum"):
        return "V3 — learned CA switch on a resistive medium"
    if kind == "route":
        return "Wave routing / transistor (fixed layout)"
    if kind:
        return str(kind)
    return "Early experiments"


def graph() -> Dict[str, Any]:
    paths = [p for p in glob.glob(os.path.join(JOBS, "*.json")) if not os.path.basename(p).startswith("eval_")]
    note_files = glob.glob(os.path.join(ROOT, "data", "runs", "*.md"))
    area_files = glob.glob(os.path.join(AREAS, "*.json"))
    key = tuple(sorted((p, os.path.getmtime(p)) for p in paths + note_files + area_files))
    if _cache["key"] == key:
        return _cache["graph"]

    by_run: Dict[str, Dict[str, Any]] = {}
    for p in paths:
        try:
            j = json.load(open(p))
        except (OSError, ValueError):
            continue
        run = j.get("run")
        if not run or run in ("—", "…"):
            continue
        j["_path"], j["_mtime"] = p, os.path.getmtime(p)
        cur = by_run.get(run)
        if not cur or (j.get("gen") or 0) > (cur.get("gen") or 0):
            by_run[run] = j

    # When each run began: its job file or its earliest checkpoint, whichever is older (history jobs carry
    # their commit time; copied-in checkpoints carry the copy time).
    first: Dict[str, float] = {}
    for d in (os.path.join(ROOT, "data"), os.path.join(ROOT, "data", "history")):
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for f in names:
            m = re.match(r"(?:route|cnn_field|cnn_es|cnn)_([0-9a-f]{4})_gen", f)
            if m:
                try:
                    t = os.path.getmtime(os.path.join(d, f))
                except OSError:
                    continue
                first[m.group(1)] = min(first.get(m.group(1), t), t)
    started = {run: min(j["_mtime"], first.get(run, j["_mtime"])) for run, j in by_run.items()}

    areas = _areas(area_files)

    cfgs = {run: _config(run, j) for run, j in by_run.items()}
    nodes = []
    for run, j in by_run.items():
        hist = j.get("hist") or []
        meta = _from_notes(run)
        parent = _parent(j.get("source"))
        nodes.append({
            "run": run,
            "path": j["_path"],
            "parent": parent if parent in by_run and parent != run else None,
            "source": j.get("source"),
            "status": j.get("status"),
            "gen": j.get("gen"),
            "total": j.get("total"),
            "best": j.get("best"),
            "started": started[run],
            "mtime": j["_mtime"],
            # a job the /whatif skill put in an area belongs to it; otherwise its notes say where it goes;
            # otherwise (resolved below) it stays in the area of the run it continues
            "family": (areas[j["area"]]["family"] if j.get("area") in areas else None) or meta["family"],
            "_fallback": _fallback_family(j),
            "area": j.get("area") if j.get("area") in areas else None,
            "title": meta["title"] or (j.get("notes") or f"run {run}"),
            "name": meta["name"],
            "description": meta["description"] or (j.get("source") or ""),
            "has_notes": meta["title"] is not None,
            "fresh": _fresh(run),
            "steps_logged": len(hist),
            **runfacts.facts(run, j, preview.best_checkpoint(run)),
        })
    # A continued run with no area or notes of its own sits in its parent's area (up the chain of continues),
    # not the generic area for its kind.
    by_node = {n["run"]: n for n in nodes}

    def family(n, seen=()):
        if n["family"]:
            return n["family"]
        par = by_node.get(n["parent"]) if n["parent"] else None
        if par and par["run"] not in seen:
            return family(par, seen + (n["run"],))
        return n["_fallback"]

    fams = {n["run"]: family(n) for n in nodes}
    for n in nodes:
        n["family"] = fams[n["run"]]
        del n["_fallback"]
    nodes.sort(key=lambda n: n["mtime"])
    fam_of = {n["run"]: n["family"] for n in nodes}
    edges = []
    for i, n in enumerate(nodes):
        run = n["run"]
        if n["parent"]:
            d = _diff(cfgs[n["parent"]], cfgs[run])
            edges.append({"from": n["parent"], "to": run, "kind": "continue", "changes": _label(d), "n_changes": len(d)})
            continue
        # A fresh run branches off the earlier run whose settings it shares most (same family preferred).
        # A separate project (the quantum experiments) starts its own tree instead.
        if by_run[run].get("independent"):
            continue
        best = None
        pick = by_run[run].get("branch_from")  # a hand-set branch point (e.g. a new medium starts from cargo)
        if not pick and n.get("area"):
            pick = areas[n["area"]].get("branch_from")  # a planned area grows from the run its idea came from
        if pick in cfgs and pick != run:
            best = (0, pick, _diff(cfgs[pick], cfgs[run]))
        for m in (nodes[:i] if best is None else []):
            d = _diff(cfgs[m["run"]], cfgs[run])
            score = sum(0.5 if (a is None or b is None) else 1.0 for _, a, b in d) + (0 if fam_of[m["run"]] == n["family"] else 3)
            if best is None or score <= best[0]:  # ties go to the most recent run
                best = (score, m["run"], d)
        if best:
            n["parent"] = best[1]
            n["parent_kind"] = "variant"
            edges.append({"from": best[1], "to": run, "kind": "variant", "changes": _label(best[2]), "n_changes": len(best[2])})
    out = {"nodes": nodes, "edges": edges, "areas": list(areas.values())}
    _cache.update(key=key, graph=out)
    return out


def _areas(files: List[str]) -> Dict[str, Dict[str, Any]]:
    """Areas the /whatif skill planned: data/areas/<id>.json with question, short name and where it branches."""
    out: Dict[str, Dict[str, Any]] = {}
    for p in files:
        try:
            a = json.load(open(p))
        except (OSError, ValueError):
            continue
        aid = str(a.get("id") or os.path.basename(p)[:-5])
        out[aid] = {
            "id": aid,
            "family": a.get("family") or f"area:{aid}",  # the family its runs carry
            "question": a.get("question") or aid,
            "short": a.get("short") or a.get("question") or aid,
            "answer": a.get("answer"),
            "answer_run": a.get("answer_run"),
            "branch_from": a.get("branch_from"),
            "created": a.get("created") or os.path.getmtime(p),
        }
    return out


def activity() -> Dict[str, str]:
    """run -> "training" or "evaluating", for runs busy right now (not cached: it changes without file edits)."""
    from web_viewer import train_panel as tp
    out: Dict[str, str] = {}
    for r in evals.running_runs():
        out[r] = "evaluating"
    for j in tp.live_jobs():
        if j.get("run") and j["run"] != "…":
            out[j["run"]] = "training"
    return out


def live_graph() -> Dict[str, Any]:
    """The graph plus each run's current activity and each area's state: planned (no runs yet),
    training / evaluating (a run in it is busy), or done."""
    g = graph()
    act = activity()
    nodes = [{**n, "activity": act.get(n["run"])} for n in g["nodes"]]
    fams: Dict[str, List[Dict[str, Any]]] = {}
    for n in nodes:
        fams.setdefault(n["family"], []).append(n)
    def state(fam: str) -> str:
        runs = fams.get(fam, [])
        if not runs:
            return "planned"
        if any(n["activity"] == "training" for n in runs):
            return "training"
        if any(n["activity"] == "evaluating" for n in runs):
            return "evaluating"
        return "done"
    areas = [{**a, "state": state(a["family"])} for a in g["areas"]]
    states = {f: state(f) for f in fams}
    return {"nodes": nodes, "edges": g["edges"], "areas": areas, "states": states,
            "stamp": f"{hash(_cache['key']) & 0xFFFFFFFF:x}-{hash(tuple(sorted(act.items()))) & 0xFFFF:x}"}
