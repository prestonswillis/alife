"""Stage, test and promote changes to the code the viewer server runs, instead of editing it live.

    python3 scripts/stage.py new NAME            copy the live code to staging/NAME (data/ linked, not copied)
    python3 scripts/stage.py diff NAME           files changed in staging/NAME since it was made
    python3 scripts/stage.py test NAME [--runs a,b] [--keep]
                                                 compile, parse, then start a test server from staging/NAME on
                                                 port 8766 and check its pages and every run's sim preview
    python3 scripts/stage.py promote NAME [--yes]
                                                 without --yes: show what would change. With --yes: only if the
                                                 last test passed on exactly these files and live hasn't changed
                                                 since staging; back up live, copy in, reload the live server,
                                                 recheck it, and roll back by itself if the recheck fails
    python3 scripts/stage.py rollback NAME       put back the live files the last promote of NAME replaced
    python3 scripts/stage.py discard NAME        move staging/NAME to the Trash
    python3 scripts/stage.py list                staging areas and their state

Staged code: web_viewer/, lab/, scripts/ and the top-level .py files (symlinks kept as links, e.g. an
experiment's code -> src). The test also runs every experiment's own tests (lab/experiments/*/src/tests). A staging area's data/
is a folder of links to the live data/ entries, except the viewer's own state (its cache, log and session
file), which the test server gets private copies of, so it never touches the live viewer's session or cache.
Each test copies the live preview cache afresh and deletes from that copy the previews of the named runs and of
one run per experiment, so those render from the staged code.
Backups of promoted files: data/.stage_backups/NAME-<time>/.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import py_compile
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

ROOT = os.environ.get("STAGE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGING = os.path.join(ROOT, "staging")
BACKUPS = os.path.join(ROOT, "data", ".stage_backups")
CODE_DIRS = ("web_viewer", "lab", "scripts")
SKIP_DIRS = {"__pycache__", ".pytest_cache"}
SKIP_FILES = {"worker.log", ".DS_Store"}
SKIP_EXT = (".pyc", ".pyo")
# the viewer's own mutable state in data/: the test server gets private copies, never links
PRIVATE_DATA = {".cache", ".viewer_state.json", "viewer.log", ".stage_backups"}
LIVE = "http://127.0.0.1:8765"
TEST_PORT = 8766
RELOADS_LIVE = ("web_viewer/", "excitable_ca/", "lab/")  # promoting these restarts the live server


# -- files ------------------------------------------------------------------------------------------------------
def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_files(base: str) -> Dict[str, str]:
    """relative path -> sha256 of every staged-code file under base."""
    out: Dict[str, str] = {}
    for name in sorted(os.listdir(base)):
        p = os.path.join(base, name)
        if name.endswith(".py") and os.path.isfile(p):
            out[name] = _sha(p)
    for d in CODE_DIRS:
        top = os.path.join(base, d)
        for dirpath, dirs, files in os.walk(top):
            dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
            for f in sorted(files):
                if f in SKIP_FILES or f.endswith(SKIP_EXT):
                    continue
                p = os.path.join(dirpath, f)
                if os.path.islink(p):
                    out[os.path.relpath(p, base)] = "link:" + os.readlink(p)
                elif os.path.isfile(p):
                    out[os.path.relpath(p, base)] = _sha(p)
            for x in os.listdir(dirpath):  # links to folders (os.walk lists them but doesn't go in)
                p = os.path.join(dirpath, x)
                if os.path.islink(p) and os.path.isdir(p) and x not in SKIP_DIRS:
                    out[os.path.relpath(p, base)] = "link:" + os.readlink(p)
    return out


def _place(src: str, dst: str) -> None:
    """Copy one staged file to dst; a symlink stays a symlink (same target)."""
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    if os.path.islink(dst) or (os.path.lexists(dst) and os.path.islink(src)):
        os.remove(dst)
    if os.path.islink(src):
        os.symlink(os.readlink(src), dst)
    else:
        shutil.copy2(src, dst)


def _prune(paths: List[str]) -> None:
    """Remove folders left empty (or holding only __pycache__) by removed files."""
    for p in paths:
        d = os.path.dirname(os.path.join(ROOT, p))
        while d.startswith(ROOT + os.sep) and os.path.isdir(d) and not os.path.islink(d):
            left = [x for x in os.listdir(d) if x not in ("__pycache__", ".DS_Store")]
            if left:
                break
            shutil.rmtree(d)  # only caches remain
            d = os.path.dirname(d)


def area(name: str) -> str:
    if not name or "/" in name or name.startswith("."):
        sys.exit(f"bad staging name {name!r}")
    return os.path.join(STAGING, name)


def meta_path(name: str, what: str) -> str:
    return os.path.join(area(name), ".stage", f"{what}.json")


def read_meta(name: str, what: str) -> Optional[dict]:
    try:
        with open(meta_path(name, what)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_meta(name: str, what: str, data: dict) -> None:
    os.makedirs(os.path.dirname(meta_path(name, what)), exist_ok=True)
    with open(meta_path(name, what), "w") as f:
        json.dump(data, f, indent=1)


def _catch_up(name: str) -> None:
    """Bring in what the live tree gained since the area was made and that nobody edits: new entries in data/
    (checkpoints, job files: linked, as when the area was made) and experiments' new frozen code versions
    (lab/experiments/<id>/versions/<v>: copied, and recorded as part of the base so they don't count as changes).
    Only the new entries are touched."""
    dst = area(name)
    live_data, mine = os.path.join(ROOT, "data"), os.path.join(dst, "data")
    have = set(os.listdir(mine)) if os.path.isdir(mine) else set()
    for x in os.listdir(live_data):
        if x not in have and x not in PRIVATE_DATA:
            os.symlink(os.path.join(live_data, x), os.path.join(mine, x))
    base = read_meta(name, "base")
    if base is None:
        return
    ignore = shutil.ignore_patterns(*SKIP_DIRS, *SKIP_FILES, *("*" + e for e in SKIP_EXT))
    added = False
    for vdir in glob.glob(os.path.join(ROOT, "lab", "experiments", "*", "versions", "*")):
        rel = os.path.relpath(vdir, ROOT)
        to = os.path.join(dst, rel)
        if not os.path.isdir(vdir) or os.path.lexists(to):
            continue
        shutil.copytree(vdir, to, ignore=ignore, symlinks=True)
        for dirpath, dirs, files in os.walk(to):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for f in files:
                fp = os.path.join(dirpath, f)
                if f in SKIP_FILES or f.endswith(SKIP_EXT):
                    continue
                base["files"][os.path.relpath(fp, dst)] = ("link:" + os.readlink(fp)) if os.path.islink(fp) else _sha(fp)
        added = True
    if added:
        write_meta(name, "base", base)


def changes(name: str) -> Tuple[Dict[str, str], List[str], List[str], List[str]]:
    """(staged files, changed, added, removed) relative to the live code when the area was made."""
    base = read_meta(name, "base")
    if base is None:
        sys.exit(f"staging/{name} has no record of what it was copied from; make it with: stage.py new {name}")
    now = code_files(area(name))
    was = base["files"]
    changed = sorted(p for p in now if p in was and now[p] != was[p])
    added = sorted(p for p in now if p not in was)
    removed = sorted(p for p in was if p not in now)
    return now, changed, added, removed


def tree_key(now: Dict[str, str], touched: List[str]) -> str:
    return hashlib.sha256("\n".join(f"{p}:{now.get(p, '-')}" for p in sorted(touched)).encode()).hexdigest()[:16]


def trash(path: str, label: str) -> str:
    dest = os.path.join(os.path.expanduser("~/.Trash"), f"{label}_{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.move(path, dest)
    return dest


# -- commands ---------------------------------------------------------------------------------------------------
def cmd_new(a) -> None:
    dst = area(a.name)
    if os.path.exists(dst):
        sys.exit(f"staging/{a.name} already exists (stage.py discard {a.name} to start over)")
    os.makedirs(dst)
    ignore = shutil.ignore_patterns(*SKIP_DIRS, *SKIP_FILES, *("*" + e for e in SKIP_EXT))
    for name in os.listdir(ROOT):
        p = os.path.join(ROOT, name)
        if name.endswith(".py") and os.path.isfile(p):
            shutil.copy2(p, os.path.join(dst, name))
    for d in CODE_DIRS:
        shutil.copytree(os.path.join(ROOT, d), os.path.join(dst, d), ignore=ignore, symlinks=True)
    data = os.path.join(dst, "data")
    os.makedirs(data)
    for name in os.listdir(os.path.join(ROOT, "data")):
        src = os.path.join(ROOT, "data", name)
        if name in PRIVATE_DATA:
            if name == ".viewer_state.json":
                shutil.copy2(src, os.path.join(data, name))
            continue
        os.symlink(src, os.path.join(data, name))
    write_meta(a.name, "base", {"made": time.time(), "files": code_files(ROOT)})
    print(f"staging/{a.name}: edit files there, then: stage.py test {a.name}")


def cmd_diff(a) -> None:
    now, changed, added, removed = changes(a.name)
    if not (changed or added or removed):
        print("no changes")
        return
    for tag, paths in (("M", changed), ("A", added), ("D", removed)):
        for p in paths:
            print(f"{tag} {p}")
    for p in changed:
        r = subprocess.run(["diff", "-u", os.path.join(ROOT, p), os.path.join(area(a.name), p)],
                           capture_output=True, text=True)
        print(r.stdout.replace(area(a.name) + "/", "staged/").replace(ROOT + "/", "live/"), end="")


def _get(url: str, timeout: float = 120.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        body = r.read()
        return r.status, body


def _get_json(url: str, timeout: float = 120.0):
    return json.loads(_get(url, timeout)[1])


def _wait_up(base: str, seconds: float, proc: Optional[subprocess.Popen] = None) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            _get(base + "/api/version", timeout=5)  # cheap: answers as soon as the app is up, however busy
            return True
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(0.2)
    return False


def _previews(base: str, runs: List[str], timeout: float = 180.0) -> Dict[str, dict]:
    """Each run's preview, asked for 8 at a time."""
    from concurrent.futures import ThreadPoolExecutor

    def one(r):
        try:
            d = _get_json(f"{base}/api/runs/preview?run={r}", timeout)
        except Exception as e:  # noqa: BLE001 - any failure is a failed preview
            d = {"ok": False, "reason": f"request failed: {e}"}
        return r, {"ok": bool(d.get("ok")), "ckpt": d.get("ckpt"), "reason": d.get("reason")}
    with ThreadPoolExecutor(8) as pool:
        return dict(pool.map(one, runs))


def _prepare_cache(name: str) -> Dict[str, Tuple[float, str]]:
    """Give the test server an empty preview cache and copies of the viewer's small caches. Returns, per experiment,
    its most recently previewed run (from the live cache's file names only)."""
    live = os.path.join(ROOT, "data", ".cache", "previews")
    mine = os.path.join(area(name), "data", ".cache", "previews")
    if os.path.isdir(mine):
        shutil.rmtree(mine)
    os.makedirs(mine)  # empty: the test server renders only the runs it is asked about
    live_top = os.path.join(ROOT, "data", ".cache")
    for f in (os.listdir(live_top) if os.path.isdir(live_top) else []):
        if f.endswith(".json") and os.path.isfile(os.path.join(live_top, f)):
            shutil.copy2(os.path.join(live_top, f), os.path.join(os.path.dirname(mine), f))
    newest: Dict[str, Tuple[float, str]] = {}
    for f in (os.listdir(live) if os.path.isdir(live) else []):
        m = re.match(r"^.*?_([0-9a-f]{4})_.*\.pt\.\d+\.([a-z0-9_]+)-[0-9a-f]{12}\.json$", f)
        # a run whose checkpoints the staging area can see (its data/ links are made when the area is)
        if m and glob.glob(os.path.join(area(name), "data", f"*_{m.group(1)}_gen*.pt")):
            t = os.path.getmtime(os.path.join(live, f))
            if m.group(2) not in newest or t > newest[m.group(2)][0]:
                newest[m.group(2)] = (t, m.group(1))
    return newest


def cmd_test(a) -> None:
    """Test only what the change can affect: the changed files compile; the changed experiments' own tests pass;
    and, if the change is to code the server runs, a test server from the staged code starts and renders one
    recent run of each changed experiment (one recent run in all, for a change to shared viewer code)."""
    _catch_up(a.name)  # checkpoints and code versions saved since the area was made
    dst = area(a.name)
    now, changed, added, removed = changes(a.name)
    touched = changed + added + removed
    print(f"{len(changed)} changed, {len(added)} added, {len(removed)} removed")
    problems: List[str] = []
    t_start = time.time()
    exps = sorted({m.group(1) for p in touched for m in [re.match(r"^lab/experiments/([^/]+)/", p)] if m})
    shared = [p for p in touched if not p.startswith("lab/experiments/")]
    serves = any(p.startswith(RELOADS_LIVE) for p in touched)

    # 1. the changed Python files compile, the changed JSON files parse
    with tempfile.TemporaryDirectory() as tmp:
        for p in changed + added:
            full = os.path.join(dst, p)
            if p.endswith(".py"):
                try:
                    py_compile.compile(full, cfile=os.path.join(tmp, "x.pyc"), doraise=True)
                except py_compile.PyCompileError as e:
                    problems.append(f"does not compile: {p}: {e.msg.strip().splitlines()[-1]}")
            elif p.endswith(".json"):
                try:
                    json.load(open(full))
                except ValueError as e:
                    problems.append(f"bad JSON: {p}: {e}")
    if problems:
        return _finish_test(a.name, now, touched, problems, {})

    # 2. the changed experiments' own tests (lab/experiments/<id>/src/tests)
    for eid in exps:
        src = os.path.join(dst, "lab", "experiments", eid, "src")
        if not os.path.isdir(os.path.join(src, "tests")):
            continue
        env0 = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env0["PYTHONDONTWRITEBYTECODE"] = "1"
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], cwd=src,
                           env=env0, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
        print(f"tests of {eid}: {last}")
        if r.returncode != 0:
            problems.append(f"tests of {eid} fail:\n{r.stdout[-1500:]}")
    if problems or not serves:  # a change to scripts only: nothing the server runs, so no server to test
        if not serves:
            print(f"no server code changed; test took {time.time() - t_start:.0f} s")
        return _finish_test(a.name, now, touched, problems, {})

    # 3. a test server from the staged code renders the sample
    log_path = os.path.join(dst, ".stage", "test_server.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(WEB_VIEWER_PORT=str(TEST_PORT), WEB_VIEWER_RELOAD="0", PYTHONDONTWRITEBYTECODE="1")
    base = f"http://127.0.0.1:{TEST_PORT}"
    try:
        _get(base + "/api/runs/graph/stamp", timeout=2)
        sys.exit(f"port {TEST_PORT} is already in use; stop that server first")
    except (urllib.error.URLError, OSError):
        pass
    want = [r.strip() for r in (a.runs or "").split(",") if r.strip()]
    newest = _prepare_cache(a.name)
    sample = set(want) | {newest[e][1] for e in exps if e in newest}
    if shared and newest:
        sample.add(max(newest.values())[1])  # shared viewer code: the most recently previewed run
    sample = sorted(sample)
    print(f"renders from the staged code: {', '.join(sample) or 'nothing'}")
    log = open(log_path, "w")
    t_up = time.time()
    proc = subprocess.Popen([sys.executable, "-u", "web_viewer/server.py"], cwd=dst, env=env, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
    results: Dict[str, dict] = {}
    try:
        if not _wait_up(base, 90, proc):
            tail = open(log_path, errors="replace").read()[-1500:]
            problems.append(f"test server did not start:\n{tail}")
            return _finish_test(a.name, now, touched, problems, {})
        try:
            status, _ = _get(base + "/", timeout=30)
            if status >= 400:
                problems.append(f"/ answered {status}")
        except Exception as e:  # noqa: BLE001
            problems.append(f"/ failed: {e}")
        print(f"test server up in {time.time() - t_up:.0f} s")
        t_r = time.time()
        results = _previews(base, sample)
        print(f"rendered in {time.time() - t_r:.0f} s")
        for r, d in sorted(results.items()):
            if not d["ok"]:
                problems.append(f"run {r} has no sim: {d['reason']}")
        print(f"test took {time.time() - t_start:.0f} s")
        if a.keep:
            print(f"test server left running at {base} (pid {proc.pid}); stop it with: kill {proc.pid}")
            proc = None
    finally:
        if proc is not None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        log.close()
    _finish_test(a.name, now, touched, problems, results)


def _finish_test(name, now, touched, problems, results) -> None:
    ok = not problems
    write_meta(name, "test", {"ok": ok, "time": time.time(), "key": tree_key(now, touched), "problems": problems,
                              "previews": {r: d["ok"] for r, d in results.items()}})
    for p in problems:
        print(f"FAIL {p}")
    print("test passed" if ok else f"test failed ({len(problems)} problem{'s' if len(problems) != 1 else ''})")
    if not ok:
        sys.exit(1)


def cmd_promote(a) -> None:
    dst = area(a.name)
    now, changed, added, removed = changes(a.name)
    touched = changed + added + removed
    if not touched:
        sys.exit("nothing to promote")
    for tag, paths in (("M", changed), ("A", added), ("D", removed)):
        for p in paths:
            print(f"{tag} {p}")
    test = read_meta(a.name, "test")
    if not test or not test.get("ok"):
        sys.exit(f"not promoted: no passing test (stage.py test {a.name})")
    if test.get("key") != tree_key(now, touched):
        sys.exit(f"not promoted: files changed since the last test (stage.py test {a.name})")
    base = read_meta(a.name, "base")["files"]
    drift = [p for p in touched
             if (_sha(os.path.join(ROOT, p)) if os.path.isfile(os.path.join(ROOT, p)) else None) != base.get(p)]
    if drift:
        sys.exit("not promoted: live changed since staging was made: " + ", ".join(drift)
                 + f"\nmake a fresh area (stage.py discard {a.name}; stage.py new {a.name}) and redo the change")
    if not a.yes:
        print(f"dry run: add --yes to promote these {len(touched)} files")
        return

    bdir = os.path.join(BACKUPS, f"{a.name}-{time.strftime('%Y%m%d-%H%M%S')}")
    for p in changed + removed:
        _place(os.path.join(ROOT, p), os.path.join(bdir, "files", p))
    record = {"name": a.name, "time": time.time(), "changed": changed, "added": added, "removed": removed}
    os.makedirs(bdir, exist_ok=True)
    with open(os.path.join(bdir, "promote.json"), "w") as f:
        json.dump(record, f, indent=1)

    for p in changed + added:
        _place(os.path.join(dst, p), os.path.join(ROOT, p))
    for p in removed:
        os.remove(os.path.join(ROOT, p))  # backed up above
    _prune(removed)
    print(f"promoted {len(touched)} files (backup: {os.path.relpath(bdir, ROOT)})")

    problems = _recheck_live(touched, test.get("previews", {}))
    if problems:
        for p in problems:
            print(f"FAIL {p}")
        print("rolling back")
        _restore(bdir)
        sys.exit(1)
    write_meta(a.name, "promoted", {"time": time.time(), "backup": bdir})
    print("live server checked: promoted")


def _reload_live(touched: List[str]) -> bool:
    """Restart the live server if the promoted files are ones it runs; True once it answers again."""
    if not any(p.startswith(RELOADS_LIVE) for p in touched):
        return True
    try:
        before = _get_json(LIVE + "/api/runs/graph/stamp", timeout=5)
    except Exception:  # noqa: BLE001
        before = None
    _settle()  # never restart a worker that is itself still starting: its shutdown can wait minutes on busy threads
    old = _server_pid()
    os.utime(os.path.join(ROOT, "web_viewer", "server.py"))  # its reloader restarts on this
    deadline = time.time() + RELOAD_WAIT
    while old is not None and _server_pid() == old and time.time() < deadline:  # the old process still answering
        time.sleep(0.2)
    return _wait_up(LIVE, max(1.0, deadline - time.time()))


RELOAD_WAIT = 300  # seconds a restart may take before it counts as failed (a busy machine: training runs)


def _settle(seconds: float = RELOAD_WAIT) -> bool:
    """Wait until the live server answers (or has been down for good): True if it answers."""
    return _wait_up(LIVE, seconds)


def _server_pid():
    """The live server worker's boot id (/api/version; new on every restart), or None if it is not answering."""
    try:
        return _get_json(LIVE + "/api/version", timeout=2).get("boot")
    except Exception:  # noqa: BLE001
        return None


def _recheck_live(touched: List[str], staged: Dict[str, bool]) -> List[str]:
    if not _reload_live(touched):
        return ["live server did not come back after the reload"]
    problems = []
    for page in ("/",):
        try:
            _get(LIVE + page, timeout=60)
        except Exception as e:  # noqa: BLE001
            problems.append(f"live {page} failed: {e}")
    if problems:
        return problems
    should = [r for r, ok in staged.items() if ok]  # the runs the test rendered from the staged code
    got = _previews(LIVE, should)
    problems += [f"live run {r} has no sim: {d['reason']}" for r, d in got.items() if not d["ok"]]
    return problems


def _restore(bdir: str) -> None:
    rec = json.load(open(os.path.join(bdir, "promote.json")))
    for p in rec["added"]:
        full = os.path.join(ROOT, p)
        if os.path.islink(full) or os.path.isfile(full):
            os.remove(full)  # a file the promote added: the backup has nothing to restore it from
    _prune(rec["added"])
    for p in rec["changed"] + rec["removed"]:
        _place(os.path.join(bdir, "files", p), os.path.join(ROOT, p))
    up = _reload_live(rec["changed"] + rec["added"] + rec["removed"])
    print(f"restored {len(rec['changed']) + len(rec['removed'])} files, removed {len(rec['added'])} added ones"
          + ("" if up else "; the live server is not answering"))


def cmd_rollback(a) -> None:
    done = read_meta(a.name, "promoted")
    if not done:
        sys.exit(f"no promote of {a.name} on record")
    _restore(done["backup"])
    os.remove(meta_path(a.name, "promoted"))


def cmd_discard(a) -> None:
    dst = area(a.name)
    if not os.path.isdir(dst):
        sys.exit(f"no staging/{a.name}")
    print(f"moved to {trash(dst, 'staging_' + a.name)}")


def cmd_list(a) -> None:
    if not os.path.isdir(STAGING):
        print("no staging areas")
        return
    for name in sorted(os.listdir(STAGING)):
        if not os.path.isdir(os.path.join(STAGING, name)) or read_meta(name, "base") is None:
            continue
        now, changed, added, removed = changes(name)
        touched = changed + added + removed
        test = read_meta(name, "test")
        state = ("promoted" if read_meta(name, "promoted") else
                 "tested" if test and test.get("ok") and test.get("key") == tree_key(now, touched) else
                 "test failed" if test and not test.get("ok") and test.get("key") == tree_key(now, touched) else
                 "untested")
        print(f"{name}: {len(touched)} files changed, {state}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("new", "diff", "rollback", "discard"):
        sub.add_parser(c).add_argument("name")
    t = sub.add_parser("test")
    t.add_argument("name")
    t.add_argument("--runs", help="runs that must have a sim (comma-separated), e.g. ones the change fixes")
    t.add_argument("--keep", action="store_true", help="leave the test server running to look at it")
    p = sub.add_parser("promote")
    p.add_argument("name")
    p.add_argument("--yes", action="store_true", help="actually promote (without it: a dry run)")
    sub.add_parser("list")
    a = ap.parse_args()
    {"new": cmd_new, "diff": cmd_diff, "test": cmd_test, "promote": cmd_promote, "rollback": cmd_rollback,
     "discard": cmd_discard, "list": cmd_list}[a.cmd](a)


if __name__ == "__main__":
    main()
