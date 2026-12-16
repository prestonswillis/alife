"""Markdown notes for a run, shown in the viewer's docs mode.

Each run's notes live in data/runs/<run>.md. A run without a notes file gets a generated summary
(configuration, training progress, evaluations) so the viewer always has something to show.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from web_viewer import evals, runconfig
from web_viewer import train_panel as tp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTES_DIR = os.path.join(ROOT, "data", "runs")


def notes_path(run: str) -> str:
    safe = "".join(c for c in run if c.isalnum() or c in "-_")
    return os.path.join(NOTES_DIR, f"{safe}.md")


def _pct(cell) -> str:
    return f"{cell[0] * 100:.1f}" if cell else "—"


def _generated(run: str, job_path: Optional[str]) -> str:
    lines: List[str] = [f"# Run {run}", ""]
    panel: Dict[str, Any] = tp.panel_from_job(job_path) if job_path and os.path.isfile(job_path) else {}
    if panel:
        lines += [
            f"**Status** {panel.get('status', '—')} · step {panel.get('gen', '—')}/{panel.get('total', '—')}"
            + (f" · best held-out cases {float(panel['best']):.3f}" if panel.get("best") is not None else "")
            + (f" · coverage {float(panel['deps']):.3f}" if panel.get("deps") else ""),
            "",
        ]
        if panel.get("notes"):
            lines += [f"> {panel['notes']}", ""]

    cfg = runconfig.run_config(run, job_path)
    for sec in cfg.get("sections", []):
        lines += [f"## {sec['name']}", "", "| setting | value |", "|---|---|"]
        lines += [f"| {k} | `{str(v).replace('|', '/')}` |" for k, v in sec["rows"]]
        lines.append("")

    rows = evals.list_evals(run)
    if rows:
        lines += ["## Evaluations", "", "| eval | gen | n | cases % | 10 % | 11 % |", "|---|--:|--:|--:|--:|--:|"]
        section = None
        for r in rows:
            if r["section"] != section:
                section = r["section"]
                lines.append(f"| **{section}** | | | | | |")
            lines.append(f"| {r['name']} | {r['gen'] if r['gen'] is not None else '—'} | {r['n'] or '—'} | "
                         f"{_pct(r['cases'])} | {_pct(r['case10'])} | {_pct(r['case11'])} |")
        lines.append("")
    rel = os.path.relpath(notes_path(run), ROOT)
    lines += ["---", "", f"*Generated from the run's files. Write your own notes in `{rel}` and they replace this page.*"]
    return "\n".join(lines)


def notes_stamp(run: Optional[str]) -> Dict[str, Any]:
    """Cheap change check for the viewer: the notes file's mtime (None while there is no file)."""
    if not run or run in ("—", "…"):
        return {"run": None, "mtime": None}
    path = notes_path(run)
    return {"run": run, "mtime": os.path.getmtime(path) if os.path.isfile(path) else None}


def run_notes(run: Optional[str]) -> Dict[str, Any]:
    if not run or run in ("—", "…"):
        return {"run": None, "markdown": "", "exists": False, "path": None}
    path = notes_path(run)
    rel = os.path.relpath(path, ROOT)
    if os.path.isfile(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            return {"run": run, "markdown": f.read(), "exists": True, "path": rel,
                    "mtime": os.path.getmtime(path)}
    return {"run": run, "markdown": _generated(run, tp.find_job_path_for_run(run)), "exists": False, "path": rel}
