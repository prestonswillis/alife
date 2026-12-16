#!/usr/bin/env python3
"""Wave switch viewer as a native desktop app — no HTTP server.

    cd /path/to/Research
    python3 web_viewer/desktop.py

Opens a native window (pywebview → WKWebView on macOS) showing static/index.html
from disk. The page calls Python in-process through ``window.pywebview.api.call``;
each call is dispatched to the same handler functions server.py exposes over HTTP,
so the browser/server mode (``python3 web_viewer/server.py``) keeps working unchanged.
"""
from __future__ import annotations

import base64
import inspect
import json
import os
import sys
import threading
import traceback
from typing import Any, Dict, Optional, get_type_hints
from urllib.parse import parse_qsl, urlsplit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import webview  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from fastapi.routing import APIRoute  # noqa: E402
from pydantic import BaseModel, ValidationError  # noqa: E402
from starlette.responses import Response  # noqa: E402

from web_viewer import server  # noqa: E402  (builds the shared WebSession)

INDEX = os.path.join(server.STATIC, "index.html")
# A file:// URL keeps pywebview from starting its own static-file HTTP server (it does
# that for plain paths), and ?desktop=1 tells the page to use the in-process bridge.
INDEX_URL = "file://" + INDEX + "?desktop=1"


def _coerce(value: str, annotation: Any) -> Any:
    if annotation is bool:
        return str(value).lower() in ("1", "true", "yes", "on")
    if annotation is int:
        return int(value)
    if annotation is float:
        return float(value)
    return value


class Bridge:
    """Exposed to JS as window.pywebview.api. One entry point: call(method, url, body)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()  # session isn't thread-safe; pywebview calls on worker threads
        self._routes = [r for r in server.app.routes if isinstance(r, APIRoute)]

    def _match(self, method: str, path: str):
        for route in self._routes:
            if method not in route.methods:
                continue
            m = route.path_regex.match(path)
            if m:
                return route, m.groupdict()
        return None, None

    def call(self, method: str, url: str, body: Optional[str] = None) -> Dict[str, Any]:
        method = (method or "GET").upper()
        parts = urlsplit(url)
        route, path_params = self._match(method, parts.path)
        if route is None:
            return {"ok": False, "status": 404, "error": f"no route for {method} {parts.path}"}

        query = dict(parse_qsl(parts.query))
        payload = json.loads(body) if body else {}
        kwargs: Dict[str, Any] = {}
        hints = get_type_hints(route.endpoint)  # server.py uses `from __future__ import annotations`
        for name in inspect.signature(route.endpoint).parameters:
            ann = hints.get(name)
            if inspect.isclass(ann) and issubclass(ann, BaseModel):
                try:
                    kwargs[name] = ann(**(payload or {}))
                except ValidationError as e:
                    return {"ok": False, "status": 422, "error": str(e)}
            elif name in path_params:
                kwargs[name] = _coerce(path_params[name], ann)
            elif name in query:
                kwargs[name] = _coerce(query[name], ann)

        try:
            with self._lock:
                result = route.endpoint(**kwargs)
        except HTTPException as e:
            return {"ok": False, "status": e.status_code, "error": str(e.detail)}
        except Exception as e:  # surface Python errors to the page like a 500
            traceback.print_exc()
            return {"ok": False, "status": 500, "error": f"{type(e).__name__}: {e}"}

        if isinstance(result, Response):
            # Binary endpoints (/api/tick, /api/lattice): ship bytes as base64 + headers.
            return {
                "ok": True,
                "status": result.status_code,
                "binary": base64.b64encode(bytes(result.body)).decode("ascii"),
                "headers": {k.lower(): v for k, v in result.headers.items()},
            }
        return {"ok": True, "status": 200, "json": result}


def main() -> None:
    try:
        server.session.load_latest()  # same as server.py's startup hook
    except Exception as e:
        print(f"waveswitch: no checkpoint loaded ({e})")

    webview.create_window(
        "Seeds",
        url=INDEX_URL,
        js_api=Bridge(),
        width=1440,
        height=900,
        min_size=(960, 600),
        background_color="#0d1117",
    )
    try:
        webview.start(debug=bool(os.environ.get("WAVESWITCH_DEBUG")))
    finally:
        server.evals.stop_all()  # window closed: stop any eval suite this app started


if __name__ == "__main__":
    main()
