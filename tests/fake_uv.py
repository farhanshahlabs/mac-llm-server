#!/usr/bin/env python3
"""Stand-in for uv in the runtime-update tests. Only what runtime_update.py calls:
  uv venv --python <ver> <dest>
  uv pip install --python <dest>/bin/python <package>==<version> [extras...]
The "installed" mlx_lm.server / mlx_vlm.server are small wrappers around the fake servers in this folder.
FAKE_UV_BROKEN=<version>: servers of that version start but exit at once (as if the new release can't load the model).
FAKE_UV_FAIL=1: every pip install fails (as if PyPI were unreachable). Calls are logged to fake_uv.txt."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STATE_DIR = os.environ.get("FAKE_STATE_DIR", ".")
args = sys.argv[1:]
with open(os.path.join(STATE_DIR, "fake_uv.txt"), "a") as f:
    f.write(" ".join(args) + "\n")

if args[:1] == ["venv"]:
    dest = args[-1]
    os.makedirs(os.path.join(dest, "bin"))
    os.makedirs(os.path.join(dest, "lib", "python3.12", "site-packages"))
    with open(os.path.join(dest, "pyvenv.cfg"), "w") as f:
        f.write("version_info = 3.12.9\n")
    os.symlink(sys.executable, os.path.join(dest, "bin", "python"))
    sys.exit(0)

if args[:2] == ["pip", "install"]:
    if os.environ.get("FAKE_UV_FAIL"):
        sys.stderr.write("error: Failed to fetch: https://pypi.org/simple/\n")
        sys.exit(2)
    py = args[args.index("--python") + 1]
    root = os.path.dirname(os.path.dirname(py))
    spec = args[args.index("--python") + 2]
    package, version = spec.split("==")
    site = os.path.join(root, "lib", "python3.12", "site-packages")
    os.makedirs(os.path.join(site, f"{package.replace('-', '_')}-{version}.dist-info"))
    exe, fake = {"mlx-lm": ("mlx_lm.server", "fake_mlx_server.py"),
                 "mlx-vlm": ("mlx_vlm.server", "fake_vlm_server.py")}[package]
    broken = os.environ.get("FAKE_UV_BROKEN") == version
    path = os.path.join(root, "bin", exe)
    with open(path, "w") as f:
        f.write("#!/bin/sh\n"
                'if [ "$1" = "--help" ]; then echo "usage: ' + exe + '"; exit 0; fi\n'
                + ('echo "ValueError: Model type fake not supported." >&2; exit 1\n' if broken else "")
                + f'exec "{sys.executable}" "{os.path.join(HERE, fake)}" "$@"\n')
    os.chmod(path, 0o755)
    sys.exit(0)

sys.stderr.write("fake uv: unsupported command\n")
sys.exit(2)
