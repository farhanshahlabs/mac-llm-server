#!/usr/bin/env python3
"""Remove LocalLLMServer from this Mac. Used by uninstall.sh, "Uninstall LLM Server.command" and the dashboard.

  python3 uninstall.py                 stop the server and remove its background service (keeps everything else)
  python3 uninstall.py --data          also: usage history, settings state, runtime copies (Application Support)
  python3 uninstall.py --logs          also: log files
  python3 uninstall.py --models        also: every downloaded model in the Hugging Face cache (other apps may use them)
  python3 uninstall.py --tools         also: the mlx-lm and mlx-vlm command-line tools (uv tool uninstall)
  python3 uninstall.py --folder        also: this program folder (with config.json)
  python3 uninstall.py --all           all of the above
  python3 uninstall.py --plan          only print what would be removed (JSON), change nothing

Paths default to the standard places; the server passes its own (--data-dir, --log-dir, --label, ...).
"""

import argparse
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~")


def _size(path):
    if os.path.isfile(path) or os.path.islink(path):
        try:
            return os.lstat(path).st_size
        except OSError:
            return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def _safe(path):
    """Only ever delete real, specific folders: never /, the home folder or a top-level folder."""
    if not path:
        return False
    p = os.path.realpath(os.path.expanduser(path))
    home = os.path.realpath(HOME)
    if p in ("/", home) or p.count(os.sep) < 3:
        return False
    if p in (os.path.join(home, d) for d in ("Library", "Documents", "Desktop", "Downloads", "Projects", ".cache")):
        return False
    return True


def hub_dir():
    return os.path.join(os.environ.get("HF_HOME", os.path.join(HOME, ".cache", "huggingface")), "hub")


def model_dirs():
    return sorted(d for d in glob.glob(os.path.join(hub_dir(), "models--*--*")) if os.path.isdir(d))


def plan(a):
    plist = os.path.join(HOME, "Library", "LaunchAgents", a.label + ".plist")
    models = model_dirs()
    items = [
        {"key": "service", "label": "Background service (starts the server at login) and the running server",
         "paths": [plist], "bytes": _size(plist) if os.path.exists(plist) else 0, "default": True, "required": True},
        {"key": "data", "label": "Usage history, saved choices and installed runtime versions",
         "paths": [a.data_dir], "bytes": _size(a.data_dir) if os.path.isdir(a.data_dir) else 0, "default": True},
        {"key": "logs", "label": "Log files", "paths": [a.log_dir],
         "bytes": _size(a.log_dir) if os.path.isdir(a.log_dir) else 0, "default": True},
        {"key": "models", "label": f"Downloaded models ({len(models)} in {hub_dir()})", "paths": models,
         "bytes": sum(_size(d) for d in models), "default": False,
         "warn": "Other apps (LM Studio, Python scripts) may use these models too."},
        {"key": "tools", "label": "The mlx-lm and mlx-vlm command-line tools (installed with uv)",
         "paths": [p for p in (os.path.join(HOME, ".local", "share", "uv", "tools", t) for t in ("mlx-lm", "mlx-vlm"))
                   if os.path.isdir(p)], "default": False, "warn": "Other programs may use them."},
        {"key": "folder", "label": "The program folder (including config.json)", "paths": [a.folder],
         "bytes": _size(a.folder) if os.path.isdir(a.folder) else 0, "default": False},
    ]
    for it in items:
        if it["key"] == "tools":
            it["bytes"] = sum(_size(p) for p in it["paths"])
    return items


def _say(text):
    print(">> " + text, flush=True)


def _rm(path):
    if not os.path.lexists(path):
        return
    if not _safe(path):
        _say(f"skipped {path} (not a safe path to delete)")
        return
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path, ignore_errors=True)
    else:
        os.remove(path)
    _say(f"removed {path}")


def stop_service(a):
    launchctl = shutil.which("launchctl")
    if launchctl:
        r = subprocess.run([launchctl, "bootout", f"gui/{os.getuid()}/{a.label}"], capture_output=True)
        _say("background service stopped" if r.returncode == 0 else "background service was not running")
    _rm(os.path.join(HOME, "Library", "LaunchAgents", a.label + ".plist"))
    if a.pid:
        try:
            os.kill(a.pid, signal.SIGTERM)
            for _ in range(40):
                time.sleep(0.5)
                os.kill(a.pid, 0)
            os.kill(a.pid, signal.SIGKILL)
        except OSError:
            pass  # gone
        _say("server stopped")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("data", "logs", "models", "tools", "all", "plan"):
        ap.add_argument("--" + k, action="store_true")
    ap.add_argument("--folder", dest="remove_folder", action="store_true")
    ap.add_argument("--label", default="com.localllm.server")
    ap.add_argument("--data-dir", default=os.path.join(HOME, "Library", "Application Support", "LocalLLMServer"))
    ap.add_argument("--log-dir", default=os.path.join(HOME, "Library", "Logs", "LocalLLMServer"))
    ap.add_argument("--folder-path", dest="folder", default=HERE)
    ap.add_argument("--uv", default=None)
    ap.add_argument("--pid", type=int, default=None, help="the running server's process (stopped first)")
    ap.add_argument("--delay", type=float, default=0, help="seconds to wait first (lets the server answer)")
    a = ap.parse_args(argv)
    a.data_dir, a.log_dir, a.folder = (os.path.expanduser(p) for p in (a.data_dir, a.log_dir, a.folder))
    if a.plan:
        print(json.dumps(plan(a), indent=1))
        return 0
    if a.all:
        a.data = a.logs = a.models = a.tools = a.remove_folder = True
    want_folder = a.remove_folder
    time.sleep(a.delay)
    stop_service(a)
    if a.models:
        for d in model_dirs():
            _rm(d)
    if a.data:
        _rm(a.data_dir)
    if a.logs:
        _rm(a.log_dir)
    if a.tools:
        uv = a.uv or shutil.which("uv") or os.path.join(HOME, ".local", "bin", "uv")
        if os.path.exists(uv):
            for t in ("mlx-lm", "mlx-vlm"):
                r = subprocess.run([uv, "tool", "uninstall", t], capture_output=True, text=True)
                _say(f"uninstalled {t}" if r.returncode == 0 else f"{t}: {(r.stderr or r.stdout).strip()[:200]}")
        else:
            _say("uv not found: mlx-lm / mlx-vlm tools left as they are")
    if want_folder:
        if os.path.isfile(os.path.join(a.folder, "server.py")):
            _rm(a.folder)
        else:
            _say(f"skipped {a.folder}: it does not look like the LocalLLMServer folder")
    _say("LocalLLMServer is uninstalled" + ("" if want_folder else f". The program folder is still here: {a.folder}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
