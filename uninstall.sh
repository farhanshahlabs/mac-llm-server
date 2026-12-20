#!/bin/bash
# Stop and remove the LocalLLMServer service. Keeps your models (~/.cache/huggingface), usage history
# (~/Library/Application Support/LocalLLMServer), logs and this folder. Add --purge to delete history + logs.
set -euo pipefail
LABEL=com.localllm.server
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null && echo ">> service stopped" || echo ">> service was not running"
rm -f "$HOME/Library/LaunchAgents/$LABEL.plist"
if [ "${1:-}" = "--purge" ]; then
  rm -rf "$HOME/Library/Application Support/LocalLLMServer" "$HOME/Library/Logs/LocalLLMServer"
  echo ">> usage history and logs deleted"
fi
echo ">> done. Models are still in ~/.cache/huggingface (delete them from the dashboard before uninstalling, or by hand)."
echo "   The MLX tools stay installed too: uv tool uninstall mlx-lm mlx-vlm"
