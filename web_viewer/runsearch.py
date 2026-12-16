"""Keyword search over every run: its name and description first, then its notes."""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List

from web_viewer import rungraph, runnotes

META_FIELDS = (("name", 4), ("title", 3), ("run", 3), ("family", 2), ("description", 1))


def _snippet(text: str, terms: List[str], width: int = 150) -> str:
    low = text.lower()
    at = min((low.find(t) for t in terms if t in low), default=0)
    start = max(0, at - width // 3)
    s = text[start:start + width]
    s = re.sub(r"[#*`>|_]+", "", s)        # markdown marks
    s = re.sub(r"\s+", " ", s).strip()
    return ("…" if start else "") + s + ("…" if start + width < len(text) else "")


def search(q: str, limit: int = 30) -> Dict[str, Any]:
    terms = [t for t in q.lower().split() if t]
    if not terms:
        return {"meta": [], "notes": []}
    nodes = {n["run"]: n for n in rungraph.graph()["nodes"]}

    def card(run: str) -> Dict[str, Any]:
        n = nodes.get(run, {})
        return {"run": run, "path": n.get("path"), "name": n.get("name") or n.get("title") or f"Run {run}",
                "family": n.get("family"), "best": n.get("best")}

    meta = []
    for run, n in nodes.items():
        score = 0
        for t in terms:
            hit = [w for f, w in META_FIELDS if t in str(n.get(f) or "").lower()]
            if not hit:
                break
            score += max(hit)
        else:
            meta.append((score, n.get("mtime") or 0, run))
    meta.sort(reverse=True)
    seen = {r for _, _, r in meta}

    notes = []
    if os.path.isdir(runnotes.NOTES_DIR):
        for f in os.listdir(runnotes.NOTES_DIR):
            if not f.endswith(".md"):
                continue
            run = f[:-3]
            if run in seen:
                continue
            try:
                text = open(os.path.join(runnotes.NOTES_DIR, f), encoding="utf-8").read()
            except OSError:
                continue
            low = text.lower()
            if all(t in low for t in terms):
                notes.append((sum(low.count(t) for t in terms), run, text))
    notes.sort(key=lambda x: -x[0])

    return {
        "meta": [card(r) for _, _, r in meta[:limit]],
        "notes": [{**card(r), "snippet": _snippet(t, terms)} for _, r, t in notes[:limit]],
    }
