#!/bin/bash
# Double-click to remove LocalLLMServer from this Mac. It asks before deleting each kind of thing.
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR" || exit 1
ask() { local a; read -r -p "$1 [y/N] " a; [[ "$a" =~ ^[Yy] ]]; }
echo "This removes LocalLLMServer from this Mac. What is on this Mac now:"
echo
/usr/bin/python3 - "$DIR" <<'PY'
import json, subprocess, sys
items = json.loads(subprocess.run([sys.executable, sys.argv[1] + "/uninstall.py", "--plan"],
                                  capture_output=True, text=True).stdout)
for i in items:
    size = f" ({i['bytes'] / 1024 ** 3:.1f} GB)" if i.get("bytes", 0) > 50 * 1024 ** 2 else ""
    print(f"  - {i['label']}{size}")
PY
echo
ask "Stop the server and remove it?" || { echo "Nothing was changed."; read -r -p "Press Enter to close."; exit 0; }
FLAGS=()
ask "Also delete usage history, saved choices and log files?" && FLAGS+=(--data --logs)
ask "Also delete ALL downloaded models? (other apps may use them too)" && FLAGS+=(--models)
ask "Also uninstall the mlx-lm and mlx-vlm tools?" && FLAGS+=(--tools)
ask "Also delete this folder ($DIR), including config.json?" && FLAGS+=(--folder)
echo
/usr/bin/python3 "$DIR/uninstall.py" ${FLAGS[@]+"${FLAGS[@]}"}
echo
read -r -p "Done. Press Enter to close."
