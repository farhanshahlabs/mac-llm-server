"""Keep mlx-lm and mlx-vlm (the model servers) up to date without putting the running server at risk.

A new version is installed side by side into its own folder (<data_dir>/runtimes/<package>-<version>), with uv,
while the current one keeps serving. Only then does the server switch to it (server_bin / vision_server_bin in
config.json) and restart. After the restart it checks that the model loads and answers (and that companion models
come up). If anything fails it switches back to the previous folder, which is still there, and restarts again: a
rollback needs no network and no reinstall. A version that failed this check is not tried again automatically.

Modes (setting runtime_updates): off | notify (check daily, show "update available") | auto (also install it, in
the daily window at runtime_update_hour, only while no request is running).
"""

import datetime
import glob
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request

# package -> (server executable, config.json key that points at it)
PACKAGES = {"mlx-lm": ("mlx_lm.server", "server_bin"), "mlx-vlm": ("mlx_vlm.server", "vision_server_bin")}
# Installed with a package when nothing says otherwise (first install): tokenizers some models' own code needs.
DEFAULT_EXTRAS = {"mlx-vlm": ["tiktoken", "xgrammar"]}
MARKER = "localllm-runtime.json"   # written last: a folder without it is an unfinished install
KEEP_PER_PACKAGE = 2               # runtime folders kept per package (the one in use and the one before)


def find_uv(configured=None):
    for c in (configured, shutil.which("uv"), os.path.expanduser("~/.local/bin/uv"), "/opt/homebrew/bin/uv",
              "/usr/local/bin/uv"):
        if c and os.path.exists(c):
            return c
    return None


def version_key(v):
    """(0, 8, 6) for "0.8.6"; None for pre-releases and anything that isn't plain dotted numbers."""
    if not v or not re.fullmatch(r"\d+(\.\d+)*", str(v)):
        return None
    return tuple(int(x) for x in str(v).split("."))


def is_newer(candidate, current):
    a, b = version_key(candidate), version_key(current)
    return a is not None and (b is None or a > b)


def env_root(bin_path):
    """The environment a server executable belongs to: <root>/bin/<exe> (symlinks resolved), or None."""
    if not bin_path or not os.path.exists(bin_path):
        return None
    real = os.path.realpath(bin_path)
    root = os.path.dirname(os.path.dirname(real))
    return root if os.path.basename(os.path.dirname(real)) == "bin" else None


def _dist_version(root, package):
    name = package.replace("-", "_")
    for d in glob.glob(os.path.join(root, "lib", "python*", "site-packages", f"{name}-*.dist-info")):
        m = re.match(re.escape(name) + r"-(.+)\.dist-info$", os.path.basename(d))
        if m:
            return m.group(1)
    return None


def _python_version(root):
    try:
        with open(os.path.join(root, "pyvenv.cfg")) as f:
            text = f.read()
        m = re.search(r"^(?:version_info|version)\s*=\s*(\d+)\.(\d+)", text, re.M)
        if m:
            return f"{m.group(1)}.{m.group(2)}"
    except OSError:
        pass
    return "3.12"


def _extras(root, package):
    """Extra packages installed with it (e.g. tiktoken, xgrammar for some models' tokenizers), so an update
    keeps them: from our own marker, else from uv's tool receipt."""
    try:
        with open(os.path.join(root, MARKER)) as f:
            return list(json.load(f).get("extras") or [])
    except (OSError, ValueError):
        pass
    try:
        with open(os.path.join(root, "uv-receipt.toml")) as f:
            text = f.read()
        names = re.findall(r'name\s*=\s*"([^"]+)"', text.split("entrypoints")[0])
        return [n for n in names if n.lower() != package.lower()]
    except OSError:
        return []


def installed(bin_path, package):
    """What a server executable runs: {"bin", "root", "version", "python", "extras"}."""
    root = env_root(bin_path)
    if not root:
        return {"bin": bin_path, "root": None, "version": None, "python": "3.12",
                "extras": list(DEFAULT_EXTRAS.get(package, []))}
    return {"bin": bin_path, "root": root, "version": _dist_version(root, package),
            "python": _python_version(root), "extras": _extras(root, package)}


def latest_version(package, url_template, timeout=15):
    """Newest release on PyPI (pre-releases ignored)."""
    url = url_template.format(package=package)
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "LocalLLMServer"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    v = (data.get("info") or {}).get("version")
    if version_key(v):
        return v
    # info.version can be a pre-release: take the newest plain release instead
    good = [k for k, files in (data.get("releases") or {}).items()
            if version_key(k) and files and not all(f.get("yanked") for f in files)]
    return max(good, key=version_key) if good else None


def _run(cmd, log, timeout):
    log("$ " + " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    out = (p.stdout + p.stderr).strip()
    if out:
        log(out[-3000:])
    if p.returncode != 0:
        raise RuntimeError(f"{os.path.basename(cmd[0])} {cmd[1]} failed (exit {p.returncode}): {out[-300:]}")
    return out


def install(uv, package, version, extras, python, runtimes_dir, log, timeout=1800):
    """Install package==version (+ extras) into its own folder. Returns the server executable's path.
    Reuses a finished earlier install of the same version."""
    exe = PACKAGES[package][0]
    dest = os.path.join(runtimes_dir, f"{package}-{version}")
    bin_path = os.path.join(dest, "bin", exe)
    if os.path.exists(os.path.join(dest, MARKER)) and os.path.exists(bin_path):
        log(f"{package} {version} is already installed in {dest}")
        return bin_path
    if os.path.isdir(dest):
        shutil.rmtree(dest)  # an unfinished earlier attempt
    os.makedirs(runtimes_dir, exist_ok=True)
    try:
        _run([uv, "venv", "--python", python, dest], log, timeout=600)
        _run([uv, "pip", "install", "--python", os.path.join(dest, "bin", "python"), f"{package}=={version}",
              *extras], log, timeout=timeout)
        if not os.path.exists(bin_path):
            raise RuntimeError(f"{exe} is missing after installing {package} {version}")
        _run([bin_path, "--help"], lambda s: None, timeout=300)  # it starts and knows its options
        with open(os.path.join(dest, MARKER), "w") as f:
            json.dump({"package": package, "version": version, "extras": list(extras), "python": python,
                       "installed_at": int(time.time())}, f)
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    return bin_path


def prune(runtimes_dir, keep_roots, log):
    """Delete old runtime folders we made, keeping the newest few per package and every folder in keep_roots."""
    keep = {os.path.realpath(r) for r in keep_roots if r}
    for package in PACKAGES:
        dirs = [d for d in glob.glob(os.path.join(runtimes_dir, f"{package}-*"))
                if os.path.exists(os.path.join(d, MARKER))]
        dirs.sort(key=lambda d: version_key(d.rsplit("-", 1)[-1]) or (), reverse=True)
        for d in dirs[KEEP_PER_PACKAGE:]:
            if os.path.realpath(d) not in keep:
                log(f"removing old runtime {d}")
                shutil.rmtree(d, ignore_errors=True)


class Updater:
    """Checks for, installs, verifies and (when needed) rolls back runtime updates.

    hooks (all callables, supplied by server.py so this module stays testable):
      current_bins() -> {"mlx-lm": path, "mlx-vlm": path}
      config_values() -> {"server_bin": value or None, ...}   what config.json says now (to switch back to)
      env_locked() -> [keys]           bin settings fixed by environment variables (then updates are off)
      write_config(changes)            save config.json keys
      restart()                        restart this server (new settings apply); does not return
      event(text, kind)                dashboard event
      busy() -> bool                   a request is running or waiting
      healthy() -> (ok, reason|None)   main model + companions ready and answering; ok None = can't tell yet
      mode() -> "off"|"notify"|"auto"
    """

    def __init__(self, state_path, runtimes_dir, uv_bin, pypi_url, hooks, verify_timeout=1200):
        self.state_path = state_path
        self.runtimes_dir = runtimes_dir
        self.uv_bin = uv_bin
        self.pypi_url = pypi_url
        self.h = hooks
        self.verify_timeout = verify_timeout
        self.lock = threading.Lock()
        self.running = False
        self.phase = None
        self.log_lines = []
        self.state = self._load()

    # ------------------------------------------------------------------ state
    def _load(self):
        try:
            with open(self.state_path) as f:
                s = json.load(f)
        except (OSError, ValueError):
            s = {}
        s.setdefault("latest", {})
        s.setdefault("failed", {})
        s.setdefault("history", [])
        s.setdefault("notified", {})
        return s

    def _save(self):
        tmp = self.state_path + ".tmp"
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=1)
        os.replace(tmp, self.state_path)

    def _log(self, text):
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        for line in str(text).splitlines() or [""]:
            self.log_lines.append(f"[{stamp}] {line}")
        self.log_lines = self.log_lines[-200:]

    def _history(self, result, versions, note=""):
        self.state["history"] = (self.state["history"] + [{"time": int(time.time()), "result": result,
                                                            "versions": versions, "note": note}])[-20:]

    # ------------------------------------------------------------------ status
    def installed(self):
        bins = self.h["current_bins"]()
        return {p: installed(bins.get(p), p) for p in PACKAGES}

    def available(self, include_failed=True):
        """{package: newer version} for packages with a newer release (known from the last check)."""
        out = {}
        for p, info in self.installed().items():
            new = self.state["latest"].get(p)
            if new and is_newer(new, info["version"]):
                if include_failed or new not in self.state["failed"].get(p, []):
                    out[p] = new
        return out

    def status(self):
        inst = self.installed()
        return {
            "mode": self.h["mode"](), "uv": self.uv_bin, "running": self.running, "phase": self.phase,
            "packages": [{"name": p, "version": inst[p]["version"], "latest": self.state["latest"].get(p),
                          "update": is_newer(self.state["latest"].get(p), inst[p]["version"]),
                          "failed": self.state["failed"].get(p, []), "extras": inst[p]["extras"],
                          "present": bool(inst[p]["bin"] and os.path.exists(inst[p]["bin"])),
                          "path": inst[p]["bin"]} for p in PACKAGES],
            "last_check": self.state.get("last_check"), "check_error": self.state.get("check_error"),
            "pending": self.state.get("pending"), "history": list(reversed(self.state["history"][-10:])),
            "log": self.log_lines[-60:],
        }

    # ------------------------------------------------------------------ check
    def check(self):
        latest, errors = {}, []
        for p in PACKAGES:
            try:
                v = latest_version(p, self.pypi_url)
                if v:
                    latest[p] = v
            except Exception as e:  # noqa: BLE001 (network: report, don't fail)
                errors.append(f"{p}: {e}")
        with self.lock:
            self.state["latest"].update(latest)
            self.state["last_check"] = int(time.time())
            self.state["check_error"] = "; ".join(errors) or None
            self._save()
        return self.available()

    # ------------------------------------------------------------------ update
    def start_update(self, auto=False, wait_idle=1800):
        """Install and switch to the newest versions in the background. Returns (started, message)."""
        if not self.uv_bin:
            return False, "uv was not found (install it from https://docs.astral.sh/uv/ or set uv_bin)."
        locked = self.h["env_locked"]()
        if locked:
            return False, ("Set by environment variables, so the server can't switch versions: "
                           + ", ".join("LLM_SERVER_" + k.upper() for k in locked))
        with self.lock:
            if self.running:
                return False, "An update is already running."
            if self.state.get("pending"):
                return False, "The last update is still being checked."
            self.running, self.phase, self.log_lines = True, "starting", []
        threading.Thread(target=self._update, args=(auto, wait_idle), daemon=True, name="runtime-update").start()
        return True, "Update started."

    def _update(self, auto, wait_idle):
        try:
            self.phase = "checking for new versions"
            self.check()
            todo = self.available(include_failed=not auto)
            if not todo:
                self._log("everything is up to date")
                return
            inst = self.installed()
            new_bins = {}
            for p, v in todo.items():
                self.phase = f"installing {p} {v}"
                self._log(f"installing {p} {v} next to {inst[p]['version'] or 'the current version'} "
                          f"(extras: {', '.join(inst[p]['extras']) or 'none'})")
                new_bins[p] = install(self.uv_bin, p, v, inst[p]["extras"], inst[p]["python"],
                                      self.runtimes_dir, self._log)
            self.phase = "waiting for running requests to finish"
            t0 = time.time()
            while self.h["busy"]():
                if time.time() - t0 > wait_idle:
                    self._log("the server stayed busy; the new version is installed and will be used next time")
                    self._history("postponed", {p: [inst[p]["version"], v] for p, v in todo.items()}, "server busy")
                    return
                time.sleep(5)
            versions = {p: [inst[p]["version"], v] for p, v in todo.items()}
            with self.lock:
                self.state["pending"] = {
                    "started": int(time.time()), "versions": versions, "auto": auto,
                    "old": {PACKAGES[p][1]: self.h["config_values"]().get(PACKAGES[p][1]) for p in todo},
                    "new": {PACKAGES[p][1]: b for p, b in new_bins.items()}}
                self._save()
            self.h["write_config"](self.state["pending"]["new"])
            self.h["event"]("runtime update: switching to " + ", ".join(f"{p} {v[1]}" for p, v in versions.items())
                            + " and restarting", "load")
            self.phase = "restarting"
            self.h["restart"]()
        except Exception as e:  # noqa: BLE001
            self._log(f"update failed: {e}")
            self._history("failed", {}, str(e)[:300])
            self._save()
            self.h["event"](f"runtime update failed before switching (nothing changed): {str(e)[:200]}", "error")
        finally:
            self.running = False
            self.phase = None

    # ------------------------------------------------------------------ after the restart
    def resume(self):
        """Called once at start-up: if we just switched to a new runtime, check it (in the background)."""
        if self.state.get("pending"):
            self.running, self.phase = True, "checking the new version"
            threading.Thread(target=self._verify, daemon=True, name="runtime-verify").start()

    def _verify(self):
        pending = self.state["pending"]
        versions = pending["versions"]
        deadline = time.time() + self.verify_timeout
        reason = "the model did not become ready in time"
        ok = None
        while time.time() < deadline:
            ok, why = self.h["healthy"]()
            reason = why or reason
            if ok or (ok is False and why and why.startswith("fatal:")):
                break
            time.sleep(5)
        if ok:
            self._history("ok", versions, why or "")
            self.state["pending"] = None
            self._save()
            self.h["event"]("runtime updated: " + ", ".join(f"{p} {a or '?'} → {b}" for p, (a, b) in versions.items()),
                            "ready")
            try:
                prune(self.runtimes_dir, [env_root(b) for b in self.h["current_bins"]().values()]
                      + [env_root(b) for b in pending["old"].values()], self._log)
            except OSError:
                pass
            self.running, self.phase = False, None
            return
        # roll back: the old folders are untouched
        for p, (_old, new) in versions.items():
            self.state["failed"].setdefault(p, [])
            if new not in self.state["failed"][p]:
                self.state["failed"][p].append(new)
        self._history("rolled back", versions, reason)
        self.state["pending"] = None
        self._save()
        self.h["write_config"](pending["old"])
        self.h["event"]("runtime update rolled back (" + reason + "): back to "
                        + ", ".join(f"{p} {a or 'previous'}" for p, (a, _b) in versions.items()), "error")
        self.phase = "rolling back"
        self.h["restart"]()

    # ------------------------------------------------------------------ daily
    def daily(self):
        """Once a day: check; in auto mode also install (only when idle, never a version that failed before)."""
        mode = self.h["mode"]()
        if mode == "off" or self.running or self.state.get("pending"):
            return
        found = self.check()
        if not found:
            return
        if mode == "auto":
            fresh = self.available(include_failed=False)
            if fresh:
                self.start_update(auto=True, wait_idle=3600)
            return
        new = {p: v for p, v in found.items() if self.state["notified"].get(p) != v}
        if new:
            self.state["notified"].update(new)
            self._save()
            self.h["event"]("update available: " + ", ".join(f"{p} {v}" for p, v in new.items())
                            + " (Dashboard → Runtime → Update now)", "info")
