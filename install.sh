#!/bin/bash
# Install LocalLLMServer on this Mac (Apple Silicon). Safe to re-run: it updates in place.
#
#   ./install.sh                                    # default model from config.json (created from the example)
#   ./install.sh --model mlx-community/Qwen3.8-27B-8bit --name m5-pro
#   ./install.sh --port 8081 --no-download          # other port; don't pre-download the default model
#   ./install.sh --profile 32gb                     # start from examples/config-32gb.json (16gb, 32gb, 64gb, team-server)
#   MLX_LM_VERSION=0.32.2 MLX_VLM_VERSION=0.8.0 ./install.sh   # pin the MLX servers
#
# Runs from this folder (it does not copy itself elsewhere). Data: ~/Library/Application Support/LocalLLMServer
# Logs: ~/Library/Logs/LocalLLMServer   Service: launchd user agent com.localllm.server
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
LABEL=com.localllm.server
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
DATA="$HOME/Library/Application Support/LocalLLMServer"
LOGS="$HOME/Library/Logs/LocalLLMServer"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

MODEL="" NAME="" PORT="" DOWNLOAD=1 PROFILE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --no-download) DOWNLOAD=0; shift ;;
    --profile) PROFILE="$2"; shift 2 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)"; exit 1 ;;
  esac
done

say() { printf '\n>> %s\n' "$*"; }
die() { printf '\n!! %s\n' "$*" >&2; exit 1; }

# 1. Requirements -------------------------------------------------------------------------------
[ "$(uname -s)" = Darwin ] || die "LocalLLMServer needs macOS (MLX runs on Apple Silicon only)."
[ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = 1 ] || die "This Mac is not Apple Silicon; MLX can't run here."
[ "$(uname -m)" = arm64 ] || die "This shell runs under Rosetta (x86_64). Open a native arm64 Terminal and re-run."
[ -x /usr/bin/python3 ] && /usr/bin/python3 -c 'import sys; assert sys.version_info >= (3, 9)' 2>/dev/null \
  || die "Needs /usr/bin/python3 (3.9+). Install the Xcode Command Line Tools: xcode-select --install"
command -v uv >/dev/null || die "Needs uv (Python tool installer). Install it with:  brew install uv
   or:  curl -LsSf https://astral.sh/uv/install.sh | sh     then re-run this script."

# 2. MLX servers (each in its own isolated uv environment) -------------------------------------------
say "Installing mlx-lm${MLX_LM_VERSION:+ $MLX_LM_VERSION} (text) and mlx-vlm${MLX_VLM_VERSION:+ $MLX_VLM_VERSION} (images)"
uv tool install --python 3.12 --force "mlx-lm${MLX_LM_VERSION:+==$MLX_LM_VERSION}"
uv tool install --python 3.12 --force "mlx-vlm${MLX_VLM_VERSION:+==$MLX_VLM_VERSION}" \
  || echo "!! mlx-vlm failed to install: text works, image requests will be refused. Re-run later to retry."
MLX_PY="$(head -1 "$HOME/.local/bin/mlx_lm.server" | sed 's/^#!//; s/ .*//')"
"$MLX_PY" -c "import mlx.core as mx, mlx_lm; print('   mlx', mx.__version__, '| metal:', mx.metal.is_available())"

# 3. Config -------------------------------------------------------------------------------------
mkdir -p "$DATA" "$LOGS" "$HOME/Library/LaunchAgents"
if [ -n "$PROFILE" ]; then
  SRC="$DIR/examples/config-$PROFILE.json"
  [ -f "$SRC" ] || die "No profile '$PROFILE'. Choose one of: $(cd "$DIR/examples" && ls config-*.json | sed 's/config-//; s/\.json//' | tr '\n' ' ')"
  if [ -f "$DIR/config.json" ]; then
    cp "$DIR/config.json" "$DIR/config.json.bak"
    say "Saved your current config.json as config.json.bak"
  fi
  /usr/bin/python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); c.pop("_about", None); json.dump(c, open(sys.argv[2], "w"), indent=2)' "$SRC" "$DIR/config.json"
  say "Created config.json from examples/config-$PROFILE.json"
fi
[ -f "$DIR/config.json" ] || { cp "$DIR/config.example.json" "$DIR/config.json"; say "Created config.json from config.example.json"; }
/usr/bin/python3 - "$DIR/config.json" "$MODEL" "$NAME" "$PORT" <<'EOF'
import json, sys
path, model, name, port = sys.argv[1:]
cfg = json.load(open(path))
if model: cfg["default_model"] = model
if name: cfg["name"] = name
if port: cfg["listen_port"] = int(port)
json.dump(cfg, open(path, "w"), indent=2)
print(f"   default model: {cfg.get('default_model')} | name: {cfg.get('name') or '(hostname)'} | port: {cfg.get('listen_port', 8080)}")
EOF
PORT="$(/usr/bin/python3 -c "import json;print(json.load(open('$DIR/config.json')).get('listen_port', 8080))")"
DEFAULT_MODEL="$(/usr/bin/python3 -c "import json;print(json.load(open('$DIR/config.json')).get('default_model', ''))")"

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | grep -v "^COMMAND" | grep -q .; then
  if ! launchctl print "gui/$(id -u)/$LABEL" >/dev/null 2>&1; then
    die "Port $PORT is already in use by another program:
$(lsof -nP -iTCP:"$PORT" -sTCP:LISTEN | tail -n +2)
   Stop it, or install on another port:  ./install.sh --port 8081"
  fi
fi

# 4. Default model (the server refuses models that aren't fully downloaded) -----------------------
if [ "$DOWNLOAD" = 1 ] && [ -n "$DEFAULT_MODEL" ]; then
  say "Downloading $DEFAULT_MODEL (skipped if already in ~/.cache/huggingface; can take a while)"
  "$MLX_PY" -c "import sys; from huggingface_hub import snapshot_download as d; print('  ', d(sys.argv[1]))" "$DEFAULT_MODEL"
fi

# 5. Self-test (fake model servers, no GPU needed) --------------------------------------------------
say "Running the server's tests (about 3 minutes)"
( cd "$DIR" && /usr/bin/python3 -W ignore -m unittest discover -s tests 2>&1 | tail -3 ) | tee /dev/stderr | grep -q "^OK" \
  || die "Tests failed: not starting the service. Details: cd \"$DIR\" && /usr/bin/python3 -m unittest discover -s tests -v"

# 6. Service --------------------------------------------------------------------------------------
say "Starting the service ($LABEL)"
sed -e "s#__HOME__#$HOME#g" -e "s#__DIR__#$DIR#g" "$DIR/launchd.plist.template" > "$PLIST"
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"

say "Waiting for the model to load (up to 15 minutes)"
for _ in $(seq 1 90); do
  if curl -sf "localhost:$PORT/admin/health" >/dev/null; then
    IP="$(ipconfig getifaddr en0 2>/dev/null || true)"
    say "LocalLLMServer is up
   Chat:       http://localhost:$PORT/
   Dashboard:  http://localhost:$PORT/dashboard   (Models: search Hugging Face; Settings; Connect an app)
   API:        http://localhost:$PORT/v1   (from other machines: http://$(scutil --get LocalHostName 2>/dev/null || hostname).local:$PORT/v1${IP:+  or  http://$IP:$PORT/v1})"
    exit 0
  fi
  sleep 10
done
die "Not healthy after 15 minutes. Check: tail -100 \"$LOGS\"/*.log"
