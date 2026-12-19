#!/usr/bin/env python3
"""Web viewer for the wave switch — GLUT feature parity, separate process.

    cd /path/to/Research
    python3 web_viewer/server.py
    # open http://127.0.0.1:8765

Does not touch main.py training or the desktop OpenGL viewer.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from web_viewer import evals, preview, rungraph, runconfig, runnotes, runsearch
from web_viewer import train_panel as tp
from web_viewer.session import WebSession

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

app = FastAPI(title="Wave switch web viewer")
session = WebSession(world_size=64)

# ---- hot reload ----
# The server restarts itself when its Python changes (uvicorn --reload, see main), and the page polls
# /api/version: a new boot id or a changed static file makes it reload (or just swap the CSS).
import json as _json
import time as _time
import uuid as _uuid

BOOT_ID = _uuid.uuid4().hex[:8]
_STATE = os.environ.get("WEB_VIEWER_STATE") or os.path.join(ROOT, "data", ".viewer_state.json")  # a test server keeps its own


def _save_state() -> None:
    """What to reopen after a restart: the loaded checkpoint and the overlay toggles."""
    try:
        with open(_STATE, "w") as f:
            _json.dump({"ckpt": session.ckpt_path, "views": dict(session.views)}, f)
    except OSError:
        pass


def _restore_state() -> None:
    try:
        st = _json.load(open(_STATE))
    except (OSError, ValueError):
        return
    for k, v in (st.get("views") or {}).items():
        if k in session.views:
            session.views[k] = bool(v)
    if st.get("ckpt") and os.path.isfile(st["ckpt"]):
        try:
            session.load_checkpoint(st["ckpt"])
        except Exception as e:  # a checkpoint that no longer loads: start fresh
            print(f"restore: couldn't reopen {os.path.basename(st['ckpt'])}: {e}")


_restore_state()


def _warm_previews() -> None:
    """Render (or read from the disk cache) every run's sim preview in the background at startup."""
    try:
        runs = sorted({n["run"] for n in rungraph.graph()["nodes"]})
        preview.warm(runs)
    except Exception as e:
        print(f"preview warm-up skipped: {e}")


_warm_previews()


class InputsBody(BaseModel):
    a: Optional[int] = None
    b: Optional[int] = None
    toggle: Optional[int] = None  # 0=A, 1=B


class StepBody(BaseModel):
    n: int = Field(1, ge=1, le=96)
    light: bool = True  # play path: skip heavy panel payload
    past_end: bool = False  # keep ticking after the episode's last tick instead of stopping there


class LayoutBody(BaseModel):
    mode: str = "random"  # fixed | random


class LoadBody(BaseModel):
    path: str


class ViewBody(BaseModel):
    name: str
    enabled: Optional[bool] = None


class ViewsBody(BaseModel):
    waves: Optional[bool] = None
    port_glow: Optional[bool] = None
    threshold: Optional[bool] = None
    modulation: Optional[bool] = None
    conducts: Optional[bool] = None


class PauseBody(BaseModel):
    paused: Optional[bool] = None


class LibrarySaveBody(BaseModel):
    name: Optional[str] = None


class LibraryRenameBody(BaseModel):
    id: str
    name: str


class LibraryLoadBody(BaseModel):
    id: str


class WatchBody(BaseModel):
    run: Optional[str] = None


class ShowRunBody(BaseModel):
    run: str


class ShowJobBody(BaseModel):
    path: str


class LibraryOpenBody(BaseModel):
    open: Optional[bool] = None


class TrainBody(BaseModel):
    layout: Optional[str] = None  # None: continue on the source run's own layout (curriculum when fresh)
    steps: int = Field(2000, ge=1, le=200000)
    seed_path: Optional[str] = None
    warm_start: bool = True


class StopBody(BaseModel):
    id: Optional[str] = None
    pid: Optional[int] = None


class EvalRunBody(BaseModel):
    run: str


@app.on_event("shutdown")
def _shutdown():
    evals.stop_all()  # don't leave a running eval step behind when the server stops


@app.on_event("startup")
def _startup():
    try:
        session.load_latest()
    except Exception as e:
        print(f"web viewer: no checkpoint loaded ({e})")


@app.get("/")
def index():
    # index.html uses paths relative to itself (so the desktop app can load it from disk).
    return RedirectResponse("/static/index.html")


@app.get("/api/frame")
def frame(light: bool = False):
    return session.frame(light=light)


@app.get("/api/lattice")
def lattice():
    """Raw RGBA bytes for the last composed frame (no base64)."""
    raw, w, h = session.lattice_bytes()
    return Response(
        content=raw,
        media_type="application/octet-stream",
        headers={
            "X-Image-W": str(w),
            "X-Image-H": str(h),
            "Cache-Control": "no-store",
        },
    )


@app.post("/api/tick")
def tick(body: StepBody = StepBody()):
    """Step + binary frame in one response for smooth play."""
    packet = session.tick_packet(body.n, light=body.light, past_end=body.past_end)
    return Response(
        content=packet,
        media_type="application/octet-stream",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/checkpoints")
def checkpoints():
    return {"checkpoints": session.list_checkpoints()}


@app.get("/api/gens/{run}")
def gens(run: str):
    return {"run": run, "gens": session.list_run_gens(run)}


@app.post("/api/load")
def load(body: LoadBody):
    try:
        path = session.load_checkpoint(body.path)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except Exception as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "path": path, "frame": session.frame()}


class ControlBody(BaseModel):
    id: str
    value: Optional[Any] = None


@app.post("/api/control")
def control(body: ControlBody):
    """One of the loaded experiment's own controls (its info["controls"])."""
    session.control(body.id, body.value)
    return {"ok": True, "frame": session.frame()}


@app.post("/api/inputs")
def inputs(body: InputsBody):
    if body.toggle is not None:
        session.toggle_input(int(body.toggle))
        session.begin_episode()
    else:
        a = session.input_bits[0] if body.a is None else int(body.a)
        b = session.input_bits[1] if body.b is None else int(body.b)
        session.set_inputs(a, b)
        session.begin_episode()
    return {"ok": True, "frame": session.frame()}


@app.post("/api/layout")
def layout(body: LayoutBody):
    if body.mode == "fixed":
        session.use_fixed_layout()
    else:
        session.use_random_layout()
    session.begin_episode()
    return {"ok": True, "frame": session.frame()}


class CaseBody(BaseModel):
    id: str


@app.post("/api/case")
def set_case(body: CaseBody):
    """Pick an input case by id (any generation: "10", "on+", "+0.6 -0.6", "east", ...)."""
    session.set_case(body.id)
    return {"ok": True, "frame": session.frame()}


@app.post("/api/reset")
def reset():
    session.begin_episode()
    return {"ok": True, "frame": session.frame()}


@app.post("/api/step")
def step(body: StepBody = StepBody()):
    session.step(body.n)
    return {"ok": True, "frame": session.frame(light=body.light)}


@app.post("/api/pause")
def pause(body: PauseBody = PauseBody()):
    paused = session.set_paused(body.paused)
    return {"ok": True, "paused": paused, "frame": session.frame()}


@app.post("/api/view")
def view(body: ViewBody):
    try:
        views = session.set_view(body.name, body.enabled)
    except KeyError as e:
        raise HTTPException(400, f"unknown view {body.name}") from e
    return {"ok": True, "views": views, "frame": session.frame()}


@app.post("/api/views")
def views(body: ViewsBody):
    for name, val in body.model_dump(exclude_none=True).items():
        if name in session.views:
            session.set_view(name, val)
    return {"ok": True, "views": dict(session.views), "frame": session.frame()}


@app.get("/api/library")
def library_list():
    return {"entries": session.list_library()}


@app.post("/api/library/save")
def library_save(body: LibrarySaveBody = LibrarySaveBody()):
    try:
        entry = session.save_to_library(body.name)
    except Exception as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "entry": entry}


@app.post("/api/library/load")
def library_load(body: LibraryLoadBody):
    try:
        path = session.load_library_entry(body.id)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except Exception as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "path": path, "frame": session.frame()}


@app.post("/api/library/rename")
def library_rename(body: LibraryRenameBody):
    try:
        entry = session.rename_library_entry(body.id, body.name)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    return {"ok": True, "entry": entry}


@app.post("/api/library/delete")
def library_delete(body: LibraryLoadBody):
    try:
        session.delete_library_entry(body.id)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    return {"ok": True}


@app.get("/api/jobs")
def jobs():
    return {"jobs": session.list_jobs()}


@app.get("/api/panel")
def panel():
    return {"panel": session.train_panel()}


@app.get("/api/catalog")
def catalog():
    return session.catalog()


@app.post("/api/show/run")
def show_run(body: ShowRunBody):
    panel = session.show_run(body.run)
    return {"ok": True, "panel": panel, "frame": session.frame()}


@app.post("/api/show/job")
def show_job(body: ShowJobBody):
    try:
        panel = session.show_job(body.path)
    except Exception as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "panel": panel, "frame": session.frame()}


@app.post("/api/library/open")
def library_open(body: LibraryOpenBody = LibraryOpenBody()):
    open_ = session.set_library_open(body.open)
    return {"ok": True, "library_open": open_, "panel": session.train_panel(), "frame": session.frame()}


@app.post("/api/watch")
def watch(body: WatchBody = WatchBody()):
    try:
        job = session.watch_job(body.run)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    return {"ok": True, "job": job, "panel": session.train_panel(), "frame": session.frame()}


@app.post("/api/unwatch")
def unwatch():
    session.unwatch()
    return {"ok": True, "frame": session.frame()}


@app.post("/api/train")
def train(body: TrainBody = TrainBody()):
    try:
        info = session.spawn_train(
            layout=body.layout,
            steps=body.steps,
            seed_path=body.seed_path,
            warm_start=body.warm_start,
        )
    except Exception as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, **info, "panel": session.train_panel(), "frame": session.frame()}


@app.post("/api/train/stop")
def train_stop(body: StopBody = StopBody()):
    try:
        info = session.stop_job(body.id, body.pid)
    except Exception as e:
        raise HTTPException(400, str(e)) from e
    return {**info, "panel": session.train_panel(), "frame": session.frame()}


@app.get("/api/config")
def run_config(run: Optional[str] = None):
    return runconfig.run_config(run, tp.find_job_path_for_run(run) if run else None)


@app.get("/api/runs/graph")
def runs_graph():
    g = rungraph.live_graph()
    preview.warm([n["run"] for n in g["nodes"]])  # render hover previews in the background
    return g


@app.get("/api/runs/graph/stamp")
def runs_graph_stamp():
    """Changes whenever the graph would: a job, note or planned area edited, or a run starting/stopping
    training or evaluation. The Explorer polls this and refetches the graph when it moves."""
    return {"stamp": rungraph.live_graph()["stamp"]}


@app.get("/api/runs/preview")
def runs_preview(run: str):
    return preview.preview(run)


@app.get("/api/notes/stamp")
def run_notes_stamp(run: Optional[str] = None):
    return runnotes.notes_stamp(run)


@app.get("/api/search")
def run_search(q: str = ""):
    return runsearch.search(q)


@app.get("/api/notes")
def run_notes(run: Optional[str] = None):
    return runnotes.run_notes(run)


@app.get("/api/evals")
def evals_list(run: Optional[str] = None):
    table = evals.lab_table(run) if run else None  # an experiment's own sections and columns
    return {"run": run, "rows": table["rows"] if table else evals.list_evals(run), "job": evals.status(run),
            "sections": table["sections"] if table else None, "columns": table["columns"] if table else None,
            "ckpt": os.path.basename(session.ckpt_path) if session.ckpt_path else None}


@app.post("/api/evals/run")
def evals_run(body: EvalRunBody):
    try:
        job = evals.start(body.run, session.ckpt_path)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, "job": job}


@app.post("/api/evals/stop")
def evals_stop(body: EvalRunBody):
    return {"ok": True, "job": evals.stop(body.run)}


@app.get("/api/version")
def version():
    """Boot id plus each static file's mtime; the page reloads when either changes."""
    files = {}
    for name in os.listdir(STATIC):
        path = os.path.join(STATIC, name)
        if os.path.isfile(path):
            files[name] = os.path.getmtime(path)
    return {"boot": BOOT_ID, "files": files}


@app.middleware("http")
async def _remember_state(request, call_next):
    resp = await call_next(request)
    if request.method == "POST" and request.url.path in ("/api/load", "/api/view", "/api/views"):
        _save_state()
    return resp


app.mount("/static", StaticFiles(directory=STATIC), name="static")


def main():
    import uvicorn

    host = os.environ.get("WEB_VIEWER_HOST", "127.0.0.1")
    port = int(os.environ.get("WEB_VIEWER_PORT", "8765"))
    print(f"Wave switch web viewer → http://{host}:{port}")
    if os.environ.get("WEB_VIEWER_RELOAD", "1") == "0":
        uvicorn.run(app, host=host, port=port, log_level="info", timeout_graceful_shutdown=2)
        return
    # Restart on any change to the viewer's Python. Experiments run in their own processes with their own code,
    # so they need no restart here; training/eval jobs run in their own sessions and keep going. The loaded
    # checkpoint is reopened from data/.viewer_state.json.
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(ROOT)  # uvicorn takes reload patterns relative to the working directory
    uvicorn.run("web_viewer.server:app", host=host, port=port, log_level="info", app_dir=ROOT, reload=True,
                reload_dirs=[here], reload_excludes=["*.pt", "*.pkl"],
                # a restart waits at most 2 s for requests still running (a busy one is cut off; the page asks again)
                timeout_graceful_shutdown=2)


if __name__ == "__main__":
    main()
