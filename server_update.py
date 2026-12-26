#!/usr/bin/env python3
"""Update LocalLLMServer itself (this folder) to a newer version, with an automatic way back.

Where a new version comes from:
  - GitHub: setting server_update_repo ("owner/name"): its latest release, else its default branch.
  - A .zip of the project (e.g. GitHub's "Download ZIP"), chosen on the dashboard.

How it is applied: the new files are unpacked and checked (every .py must compile, server.py must have a VERSION),
the current program files are copied to <data_dir>/server-backups/<version>-<time>, then the new files are copied
over this folder. config.json and any file the new version doesn't ship are kept. Then the server restarts.

A guard process, started from the BACKUP copy of this file (known-good code), waits for the restarted server to
report healthy. If it doesn't within the time limit (the new code crashes, the model never loads), the guard
copies the backup back and restarts the server. So even a broken update can't leave the server down.
"""

import argparse
import datetime
import io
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
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
KEEP = {"config.json", "config.json.bak", ".DS_Store"}          # never overwritten by an update
SKIP_DIRS = {"__pycache__", ".git", ".github", "node_modules"}
VERSION_RE = re.compile(r'^VERSION\s*=\s*"([^"]+)"', re.M)


def version_key(v):
    parts = re.findall(r"\d+", str(v or ""))
    return tuple(int(x) for x in parts[:4]) if parts else ()


def is_newer(candidate, current):
    return bool(version_key(candidate)) and version_key(candidate) > version_key(current)


def read_version(folder):
    try:
        with open(os.path.join(folder, "server.py")) as f:
            m = VERSION_RE.search(f.read())
        return m.group(1) if m else None
    except OSError:
        return None


# ---------------------------------------------------------------------- GitHub
def _get(url, timeout=20, accept="application/vnd.github+json"):
    req = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "LocalLLMServer"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def repo_name(text):
    """ "owner/name" from what someone pastes: owner/name, https://github.com/owner/name(.git), git@github.com:owner/name."""
    t = (text or "").strip()
    t = re.sub(r"^(https?://)?(www\.)?github\.com[/:]", "", t)
    t = re.sub(r"^git@github\.com:", "", t)
    t = re.sub(r"(\.git)?/*$", "", t)
    m = re.match(r"([\w.-]+)/([\w.-]+)", t)
    return f"{m.group(1)}/{m.group(2)}" if m else None


def latest_on_github(repo, api="https://api.github.com"):
    """{"version", "zip_url", "notes", "source"} of the newest release, else of the default branch."""
    repo = repo_name(repo)
    if not repo:
        raise ValueError("server_update_repo must be a GitHub repository, like owner/name or https://github.com/owner/name")
    try:
        rel = json.loads(_get(f"{api}/repos/{repo}/releases/latest"))
        return {"version": rel.get("tag_name", "").lstrip("v"), "zip_url": rel["zipball_url"],
                "notes": (rel.get("body") or "")[:4000], "source": f"release {rel.get('tag_name')}"}
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    meta = json.loads(_get(f"{api}/repos/{repo}"))
    branch = meta.get("default_branch") or "main"
    raw = _get(f"https://raw.githubusercontent.com/{repo}/{branch}/server.py", accept="text/plain").decode()
    m = VERSION_RE.search(raw)
    return {"version": m.group(1) if m else None, "zip_url": f"https://codeload.github.com/{repo}/zip/refs/heads/{branch}",
            "notes": "", "source": f"branch {branch}"}


# ---------------------------------------------------------------------- unpack and check
def unpack(zip_bytes, dest):
    """Unpack a project .zip into dest; returns the folder inside it that holds server.py."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        for n in z.namelist():
            p = os.path.normpath(n)
            if p.startswith("..") or os.path.isabs(p):
                raise ValueError(f"unsafe path in the zip: {n}")
        z.extractall(dest)
    for root, dirs, files in os.walk(dest):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        if "server.py" in files and "settings_registry.py" in files:
            return root
    raise ValueError("this .zip does not contain LocalLLMServer (no server.py / settings_registry.py found)")


def check_package(folder):
    """The new files must be a LocalLLMServer and every .py must compile. Returns its version."""
    version = read_version(folder)
    if not version:
        raise ValueError("server.py in the new files has no VERSION")
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            if f.endswith(".py"):
                try:
                    py_compile.compile(os.path.join(root, f), cfile=os.path.join(tempfile.gettempdir(), "llmsrv-check.pyc"),
                                       doraise=True)
                except py_compile.PyCompileError as e:
                    raise ValueError(f"{os.path.relpath(os.path.join(root, f), folder)} does not compile: {e.msg[:300]}")
    return version


def _files(folder):
    out = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), folder)
            if rel not in KEEP and not f.endswith(".pyc"):
                out.append(rel)
    return out


def backup(folder, backups_dir, version):
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = os.path.join(backups_dir, f"{version or 'unknown'}-{stamp}")
    for rel in _files(folder):
        src = os.path.join(folder, rel)
        if os.path.getsize(src) > 50 * 1024 * 1024:
            continue  # not program files (e.g. a model someone put here)
        os.makedirs(os.path.dirname(os.path.join(dest, rel)), exist_ok=True)
        shutil.copy2(src, os.path.join(dest, rel))
    return dest


def apply(new_folder, folder):
    """Copy the new files over the program folder. Returns the files that did not exist before."""
    added = []
    for rel in _files(new_folder):
        dst = os.path.join(folder, rel)
        if not os.path.exists(dst):
            added.append(rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".updating"
        shutil.copy2(os.path.join(new_folder, rel), tmp)
        os.replace(tmp, dst)
    return added


def restore(backup_dir, folder, added=()):
    for rel in _files(backup_dir):
        dst = os.path.join(folder, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(os.path.join(backup_dir, rel), dst)
    for rel in added:
        p = os.path.join(folder, rel)
        if os.path.isfile(p) and not os.path.exists(os.path.join(backup_dir, rel)):
            os.remove(p)


def prune_backups(backups_dir, keep=3):
    try:
        dirs = sorted((os.path.join(backups_dir, d) for d in os.listdir(backups_dir)), key=os.path.getmtime)
    except OSError:
        return
    for d in dirs[:-keep]:
        if os.path.isfile(os.path.join(d, "server.py")):
            shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------- guard
def _healthy(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/admin/health", timeout=5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save(path, state):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, path)


def guard(a):
    """Runs from the backup copy. Waits for the updated server; restores the backup if it never gets healthy."""
    deadline = time.time() + a.timeout
    while time.time() < deadline:
        st = _load(a.state)
        pending = st.get("pending")
        if not pending or pending.get("id") != a.id:
            return 0  # the server finished its own check (ok or rolled back)
        if pending.get("healthy"):
            return 0
        time.sleep(3)
    st = _load(a.state)
    pending = st.get("pending") or {}
    if pending.get("id") != a.id:
        return 0
    restore(a.backup, a.folder, pending.get("added") or [])
    st["pending"] = None
    st.setdefault("history", []).append({"time": int(time.time()), "result": "rolled back",
                                         "versions": pending.get("versions"),
                                         "note": "the updated server did not become healthy in time (restored by the guard)"})
    st.setdefault("failed", [])
    if pending.get("versions", [None, None])[1] not in st["failed"]:
        st["failed"].append(pending.get("versions", [None, None])[1])
    _save(a.state, st)
    _restart(a)
    return 1


def _restart(a):
    launchctl = shutil.which("launchctl")
    if a.label and launchctl:
        r = subprocess.run([launchctl, "print", f"gui/{os.getuid()}/{a.label}"], capture_output=True)
        if r.returncode == 0:
            subprocess.run([launchctl, "kickstart", "-k", f"gui/{os.getuid()}/{a.label}"], capture_output=True)
            return
    # Not run by launchd (started by hand): stop it and start it again from the restored files.
    if a.pid:
        try:
            os.kill(a.pid, signal.SIGTERM)
            time.sleep(5)
            os.kill(a.pid, signal.SIGKILL)
        except OSError:
            pass
    subprocess.Popen([sys.executable, os.path.join(a.folder, "server.py")], start_new_session=True, cwd=a.folder,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard", action="store_true")
    ap.add_argument("--state")
    ap.add_argument("--id")
    ap.add_argument("--folder")
    ap.add_argument("--backup")
    ap.add_argument("--label")
    ap.add_argument("--pid", type=int)
    ap.add_argument("--timeout", type=float, default=1500)
    a = ap.parse_args(argv)
    if a.guard:
        return guard(a)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
