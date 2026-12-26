#!/bin/bash
# Remove LocalLLMServer from this Mac (see uninstall.py for details).
#   ./uninstall.sh            stop the server and remove its background service (keeps models, history, this folder)
#   ./uninstall.sh --purge    also delete usage history, logs and installed runtime versions
#   ./uninstall.sh --all      also delete downloaded models, the mlx-lm / mlx-vlm tools and this folder
# Or pick items: --data --logs --models --tools --folder. Easiest: double-click "Uninstall LLM Server.command".
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
ARGS=()
for a in "$@"; do
  case "$a" in
    --purge) ARGS+=(--data --logs) ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    *) ARGS+=("$a") ;;
  esac
done
exec /usr/bin/python3 "$DIR/uninstall.py" ${ARGS[@]+"${ARGS[@]}"}
