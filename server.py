#!/usr/bin/env python3
"""LocalLLMServer: serves local MLX models on one Apple Silicon Mac, robustly.

An OpenAI-compatible API (default port 8080) in front of mlx_lm.server / mlx_vlm.server, which it starts
and supervises itself (port 8090). Run one per machine; a router (e.g. LocalLLMProxy) can spread work over several.

Built for unattended / overnight use: slow is fine, crashing is not.

Reliability
- A supervisor thread restarts the model automatically if it dies, hangs, or its generation
  thread crashes (detected from the server log, not just from failed requests), with backoff.
- Client disconnects never restart the model. A request that fails because the model crashed
  is retried transparently after recovery; a reply cut off mid-stream ends with a clear error
  instead of a silent truncation.
- Requests are queued inside the proxy and served one at a time, in order. Clients that hang
  up while queued cost nothing.
- Memory limits (max context, prompt cache, prefill step) are computed from this machine's GPU
  memory and the model's size, so a bigger Mac automatically gets bigger limits. Out-of-memory
  crashes shrink the limits (persisted in adaptive.json); a stable day raises them again.
  Conversations that outgrow the context are compacted (compaction.py); prompts that still cannot fit
  are rejected with OpenAI's context_length_exceeded error, and max_tokens is capped to what fits.
- Keeps the Mac awake while requests are running or queued. Cleans up an orphaned model server
  left by a previous proxy and stops the model cleanly on SIGTERM.

Features
- Runs ONE local model at a time; switching models needs the current one idle for
  IDLE_SWITCH_SECONDS. Optional "remote" models forward to other machines' OpenAI-compatible
  servers with no local bookkeeping.
- Streams replies to clients as they are produced (SSE), CORS headers, a real /v1/models.
- Logs token usage to SQLite; dashboard at /dashboard; health at /admin/health, status at
  /admin/status, POST /admin/restart|stop|load.
- Loads the default model on startup, and again at 6pm daily if you had unloaded it.
- Presets (named model + defaults, used like model names), optional API keys with per-key rate limits,
  a Settings page, Hugging Face model search, and copy-paste connection snippets for common apps.

Settings come from config.json next to this file (see config.example.json) or LLM_SERVER_* env vars. Every
setting is listed, with its default and meaning, in settings_registry.py (and on the dashboard's Settings card).
"""

import datetime
import errno
import http.client
import json
import os
import re
import select
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx_profile  # noqa: E402  (hardware/model-aware limits + crash-adaptive state)
import runtime_update  # noqa: E402  (side-by-side mlx-lm / mlx-vlm updates with rollback)
import server_update  # noqa: E402  (updates of this server's own files, with backup and a guard)
import performance  # noqa: E402  (max / balanced / power save / auto modes and the timed throttle)
import compaction  # noqa: E402  (shortens conversations that outgrow the context window)
import model_catalog  # noqa: E402  (downloaded models, default, disabled, background downloads)
import usage_store  # noqa: E402  (SQLite usage/event/health history for the dashboard)
import reply_budget  # noqa: E402  (keeps replies inside max_tokens instead of cut off mid-thought)
import translation  # noqa: E402  (plain chat requests -> a translation model's own prompt)
import reasoning  # noqa: E402  (reasoning levels mapped onto what the model's template accepts)
import presets as presets_mod  # noqa: E402  (named model + default settings, used like a model name)
import settings_registry  # noqa: E402  (every setting, documented; drives the Settings page)


HERE = os.path.dirname(os.path.abspath(__file__))


CONFIG_PATH = os.environ.get("LLM_SERVER_CONFIG") or os.path.join(HERE, "config.json")


def _load_config():
    """Optional config.json next to this file (or $LLM_SERVER_CONFIG). See config.example.json."""
    path = CONFIG_PATH
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        sys.stderr.write(f"WARNING: could not read {path}: {e}; using defaults\n")
        return {}


_CONFIG = _load_config()


def _env(name, default, cast=str):
    """Setting lookup: environment variable LLM_SERVER_<NAME>, then config.json key <name>, then default."""
    v = os.environ.get("LLM_SERVER_" + name)
    if v in (None, ""):
        v = _CONFIG.get(name.lower())
    return cast(v) if v not in (None, "") else default


def _find_server_bin(name="mlx_lm.server"):
    for c in (shutil.which(name), os.path.expanduser(f"~/.local/bin/{name}"),
              f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}"):
        if c and os.path.exists(c):
            return c
    return name


def _python_of(script):
    """The interpreter named in a console script's shebang (pipx/venv installs point at their own
    Python, which is the one that has mlx installed)."""
    try:
        with open(script, "rb") as f:
            first = f.readline().decode(errors="ignore").strip()
        if first.startswith("#!"):
            exe = first[2:].split()[0]
            if not exe.endswith("/env") and os.path.exists(exe):
                return exe
    except OSError:
        pass
    return None


MLX_SERVER_BIN = _env("SERVER_BIN", _find_server_bin())
MLX_PYTHON = _env("MLX_PYTHON", _python_of(MLX_SERVER_BIN))
_LM_TYPES_SCRIPT = r"""
import importlib.util, json, os, re
spec = importlib.util.find_spec("mlx_lm")
d = os.path.dirname(spec.origin)
types = [f[:-3] for f in os.listdir(os.path.join(d, "models")) if f.endswith(".py") and not f.startswith("_")]
remap = {}
try:
    src = open(os.path.join(d, "utils.py")).read()
    m = re.search(r"MODEL_REMAPPING\s*=\s*\{(.*?)\}", src, re.S)
    if m:
        remap = dict(re.findall(r"[\"']([\w.-]+)[\"']\s*:\s*[\"']([\w.-]+)[\"']", m.group(1)))
except OSError:
    pass
print(json.dumps({"types": types, "remap": remap}))
"""
_lm_types_cache = {}


def _lm_model_types():
    """{"types": [...], "remap": {...}}: the model architectures the installed mlx-lm can load, or None if unknown
    (then every model is assumed to load). Read from its package folder, without importing it; cached until
    the runtime is updated."""
    if "v" not in _lm_types_cache:
        v = None
        if MLX_PYTHON and os.path.exists(MLX_PYTHON):
            try:
                out = subprocess.run([MLX_PYTHON, "-I", "-c", _LM_TYPES_SCRIPT], capture_output=True, text=True,
                                     timeout=30)
                v = json.loads(out.stdout) if out.returncode == 0 else None
                if v is not None and not v.get("types"):
                    v = None
            except (OSError, ValueError, subprocess.SubprocessError):
                v = None
        _lm_types_cache["v"] = v
    return _lm_types_cache["v"]


def lm_can_load(model):
    """False only when we know mlx-lm has no code for the model's architecture (e.g. qwen4_moe on mlx-lm 0.32):
    such a model always runs on mlx_vlm.server."""
    known = _lm_model_types()
    if not known:
        return True
    mtype = mlx_profile.model_type(resolve_model(model))
    if not mtype:
        return True
    mtype = known["remap"].get(mtype, mtype)
    return mtype in known["types"] or mtype.replace("-", "_") in known["types"]


# Model to keep loaded. Set "default_model" in config.json (or pick a default on the dashboard).
DEFAULT_MODEL = _env("DEFAULT_MODEL", "mlx-community/Qwen2.5-7B-Instruct-4bit")

# Some clients send short model ids instead of the full HF repo path. "model_aliases" in
# config.json maps those (case-insensitive) to the real repo id before anything is compared
# against or started.
MODEL_ALIASES = {str(k).strip().lower(): v for k, v in (_CONFIG.get("model_aliases") or {}).items()}


def resolve_model(name):
    """Real HF repo id for a requested name: no name (or "default") => the default model, aliases mapped."""
    if not name or not name.strip() or name.strip().lower() == "default":
        return catalog.default()
    return MODEL_ALIASES.get(name.strip().lower(), name.strip())


FIT_SHARE = 0.85   # a model's weights may use at most this share of GPU memory (the rest is context)


def _disk_free_gib():
    try:
        os.makedirs(model_catalog.hub_dir(), exist_ok=True)
        return round(shutil.disk_usage(model_catalog.hub_dir()).free / 1024 ** 3, 1)
    except OSError:
        return None


_REFUSAL_RE = re.compile(r"cannot fit the APC prefill memory budget|Insufficient memory to merge the APC prefill"
                         r"|Insufficient memory for APC prefill", re.I)
# The GPU itself ran out of memory while reading a long prompt (mlx_vlm answers 500 "Generation failed: [METAL] ...").
# The process usually survives, but it is restarted anyway before the (shortened) prompt is tried again.
_METAL_OOM_RE = re.compile(r"kIOGPUCommandBufferCallbackErrorOutOfMemory|\[METAL\][^\n]{0,80}Insufficient Memory")


def _memory_refusal(data):
    """mlx_vlm.server's "this prompt does not fit in memory" error text, if `data` carries it."""
    text = data.decode("utf-8", "replace") if isinstance(data, (bytes, bytearray)) else str(data or "")
    m = _REFUSAL_RE.search(text) or _METAL_OOM_RE.search(text)
    return m.group(0) if m else None


def _looks_like_memory_trouble(text):
    """A failed start that lower memory limits could fix: out of memory, killed by the system, or too slow to load."""
    return bool(mlx_profile.is_oom_log_text(text) or re.search(r"code -9\b|code -6\b|Timed out|timed out", text))


def _log_tail(path, size=6000):
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - size))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def _is_metal_oom(refusal):
    return bool(refusal and _METAL_OOM_RE.search(refusal))


def _dir_size(path):
    """Bytes of the weight files in a folder (e.g. a drafter), 0 if unknown."""
    total = 0
    try:
        for name in os.listdir(path):
            if name.endswith((".safetensors", ".npz", ".bin")):
                total += os.path.getsize(os.path.join(path, name))
    except OSError:
        return 0
    return total


UPSTREAM_HOST = "127.0.0.1"
UPSTREAM_PORT = _env("UPSTREAM_PORT", 8090, int)
VERSION = "1.4.1"
MACHINE_NAME = _env("NAME", socket.gethostname().split(".")[0])  # shown on the dashboard and to LocalLLMProxy
MAX_GPU_GIB = _env("MAX_GPU_GIB", 0, float)  # cap on memory the model may use (0 = MLX's own limit, ~75% of RAM)
UPSTREAM = f"http://{UPSTREAM_HOST}:{UPSTREAM_PORT}"
LISTEN_HOST = _env("LISTEN_HOST", "127.0.0.1")  # use 0.0.0.0 to serve other machines on your network
LISTEN_PORT = _env("LISTEN_PORT", 8080, int)
IDLE_SWITCH_SECONDS = _env("IDLE_SWITCH_SECONDS", 300, int)
# Models that may push out the current one as soon as nothing is running, without the idle wait above (e.g. a
# translation model on a small Mac that can't hold it beside the main model). "eager_switch_models" in config.json.
EAGER_SWITCH_MODELS = [m for m in (_CONFIG.get("eager_switch_models") or []) if m]
if os.environ.get("LLM_SERVER_EAGER_SWITCH_MODELS") is not None:
    EAGER_SWITCH_MODELS = [m.strip() for m in os.environ["LLM_SERVER_EAGER_SWITCH_MODELS"].split(",") if m.strip()]
# Idle this long on a model that isn't the default => load the default again (0 = stay). Pairs with the above.
RETURN_TO_DEFAULT_SECONDS = _env("RETURN_TO_DEFAULT_SECONDS", 0, int)
DAILY_RESTART_HOUR = _env("DAILY_LOAD_HOUR", 18, int)      # local time: reload the model if it was unloaded
DAILY_RESTART_MINUTE = _env("DAILY_LOAD_MINUTE", 0, int)

DATA_DIR = os.path.expanduser(_env("DATA_DIR", "~/Library/Application Support/LocalLLMServer"))
# Runtime updates (runtime_update.py): installed side by side under DATA_DIR/runtimes, checked, rolled back on failure.
RUNTIME_UPDATES = _env("RUNTIME_UPDATES", "notify")
RUNTIME_UPDATE_HOUR = _env("RUNTIME_UPDATE_HOUR", 4, int)
RUNTIME_VERIFY_SECONDS = _env("RUNTIME_VERIFY_SECONDS", 1200, int)
PYPI_URL = _env("PYPI_URL", "https://pypi.org/pypi/{package}/json")
UV_BIN = runtime_update.find_uv(_env("UV_BIN", None))
LAUNCHD_LABEL = _env("LAUNCHD_LABEL", "com.localllm.server")
SERVER_UPDATE_REPO = _env("SERVER_UPDATE_REPO", "")
GITHUB_API_URL = _env("GITHUB_API_URL", "https://api.github.com")
PERFORMANCE_MODE = _env("PERFORMANCE_MODE", "max")
POWER_SAVE_DUTY_PCT = _env("POWER_SAVE_DUTY_PCT", 100, int)
BALANCED_DUTY_PCT = _env("BALANCED_DUTY_PCT", 70, int)
THROTTLE_DUTY_PCT = _env("THROTTLE_DUTY_PCT", 25, int)
AUTO_IDLE_SECONDS = _env("AUTO_IDLE_SECONDS", 120, int)
THROTTLE_HOLD_SECONDS = _env("THROTTLE_HOLD_SECONDS", 300, int)
DB_PATH = os.path.join(DATA_DIR, "usage.db")
REMOTES_PATH = os.path.join(DATA_DIR, "remotes.json")
ADAPTIVE_PATH = os.path.join(DATA_DIR, "adaptive.json")
LOG_DIR = os.path.expanduser(_env("LOG_DIR", "~/Library/Logs/LocalLLMServer"))
CHILD_LOG_PATH = os.path.join(LOG_DIR, "mlxserver-child.log")

# Robustness tuning. Slow is fine; crashing is not.
SUPERVISE_INTERVAL = _env("SUPERVISE_INTERVAL", 3.0, float)    # watchdog tick
LOAD_TIMEOUT = _env("LOAD_TIMEOUT", 900, int)                  # max time for the model to load
RECOVERY_WAIT = _env("RECOVERY_WAIT", 900, int)                # how long a request waits for the model to come back
MAX_ATTEMPTS = _env("MAX_ATTEMPTS", 4, int)                    # tries per request across crashes
STALL_SECONDS = _env("STALL_SECONDS", 3600, int)               # no output + no server log activity => hung (also: max wait for a first token)
CANARY_INTERVAL = _env("CANARY_INTERVAL", 600, int)            # idle health check (tiny completion)
CANARY_TIMEOUT = _env("CANARY_TIMEOUT", 180, int)
QUICK_CRASH_SECONDS = _env("QUICK_CRASH_SECONDS", 120, int)    # crash sooner than this after start = unstable
BACKOFF_CAP = _env("BACKOFF_CAP", 300, int)
KEEP_AWAKE_GRACE = _env("KEEP_AWAKE_GRACE", 600, int)          # keep the Mac awake this long after the last request
CHILD_LOG_MAX_BYTES = _env("LOG_MAX_MB", 20, int) * 1024 * 1024  # model-server logs are rotated past this
LOG_KEEP = max(1, _env("LOG_KEEP", 3, int))                         # ...keeping this many old copies (.1 newest)
KEEP_AWAKE = _env("KEEP_AWAKE", 1, int)
REJECT_WHEN_BUSY = _env("REJECT_WHEN_BUSY", 1, int)           # 1 = admit by capacity, else answer "busy, try later" (0 = queue strictly one at a time)
MAX_CONCURRENT = _env("MAX_CONCURRENT", 2, int)               # most requests the model generates for at the same time
RESERVE_OUTPUT_TOKENS = _env("RESERVE_OUTPUT_TOKENS", 4096, int)  # reply length assumed when budgeting a request's memory
MEMORY_PRESSURE_PCT = _env("MEMORY_PRESSURE_PCT", 92, int)   # model memory above this % of the GPU limit => no second request
BUSY_RETRY_AFTER = _env("BUSY_RETRY_AFTER", 60, int)           # Retry-After hint (seconds) sent with that answer
PROMPT_CACHE_SIZE = _env("PROMPT_CACHE_SIZE", 1, int)         # conversations the server keeps cached (each can be several GB)
CACHE_IDLE_RESTART = _env("CACHE_IDLE_RESTART", 600, int)     # idle this long => restart the model to free its prompt cache (0 = off)
CACHE_IDLE_MIN_GIB = _env("CACHE_IDLE_MIN_GIB", 1.0, float)   # ...but only if the cache holds at least this much
ABANDON_GRACE = _env("ABANDON_GRACE", 15, int)                # client gone this long => cancel its generation
MODEL_SAMPLING_DEFAULTS = _env("MODEL_SAMPLING_DEFAULTS", 1, int)  # use the model's own generation_config.json
SAMPLE_INTERVAL = _env("SAMPLE_INTERVAL", 30, int)            # health sample cadence for the dashboard charts
# Vision mode: mlx_lm.server is text-only for most vision-language models, so a request with an image
# switches the model to mlx_vlm.server (same weights, same port) and back to mlx_lm.server once idle.
REQUIRE_DOWNLOADED = _env("REQUIRE_DOWNLOADED", 1, int)  # refuse models that aren't downloaded (no silent 20 GB downloads)
VISION_MODE = _env("VISION_MODE", 1, int)
VISION_SERVER_BIN = _env("VISION_SERVER_BIN", _find_server_bin("mlx_vlm.server"))
VISION_IDLE_SECONDS = _env("VISION_IDLE_SECONDS", 300, int)   # idle this long on the vision server => back to text
VISION_MAX_PIXELS = _env("VISION_MAX_PIXELS", mlx_profile.VISION_MAX_PIXELS, int)  # images are downscaled to at most this many pixels
mlx_profile.VISION_MAX_PIXELS = VISION_MAX_PIXELS  # the request size estimate uses the same cap
VISION_THINKING = _env("VISION_THINKING", 1, int)             # same thinking default as mlx_lm.server's chat template
# Speculative decoding: {"<model>": "<drafter folder>"} or {"<model>": {"path": ..., "kind": "mtp"}}. A model with a
# drafter always runs on mlx_vlm.server, which makes a small draft model (e.g. the model's own MTP head, see
# tools/make_mtp_drafter.py) guess a few tokens that the big model checks in one pass: about 2x faster writing.
DRAFT_MODELS = {}
for _m, _d in (_CONFIG.get("draft_models") or {}).items():
    _d = {"path": _d} if isinstance(_d, str) else dict(_d)
    _d["path"] = os.path.expanduser(_d.get("path", ""))
    _d.setdefault("kind", "mtp")
    DRAFT_MODELS[_m] = _d
# A model with a drafter runs one request at a time (fastest for one caller). "off": run it without the drafter,
# MAX_CONCURRENT requests at once (better when several callers wait). Switchable at runtime: POST /admin/serving_mode.
DRAFTER_MODE = _env("DRAFTER_MODE", "on")
VLM_LOG_PROGRESS_INTERVAL = _env("VLM_LOG_PROGRESS_INTERVAL", 200, int)  # tokens between mlx_vlm progress log lines
HF_OFFLINE = _env("HF_OFFLINE", 1, int)  # with require_downloaded: load models without asking Hugging Face first
VLM_PREFIX_CACHE = _env("VLM_PREFIX_CACHE", 1, int)  # mlx_vlm.server prefix cache (in memory): reuse long conversations
# Memory mlx_vlm's prefix cache keeps free beyond its own budget (its default is 10% of GPU memory, ~5.6 GB
# on a 64 GB Mac, which costs ~40k tokens of context). GiB.
APC_RESERVE_GIB = _env("APC_RESERVE_GIB", mlx_profile.APC_RESERVE_BYTES / 1024 ** 3, float)
# KV-cache quantization on mlx_vlm.server: 0 = off, 8 = half the memory per token (about 2x the context).
# A number for every model, or {"<model>": bits}.
_KV_BITS_RAW = _CONFIG.get("kv_bits") if os.environ.get("LLM_SERVER_KV_BITS") in (None, "") else os.environ["LLM_SERVER_KV_BITS"]
# Conversations that outgrow the context window are shortened instead of refused (see compaction.py).
AUTO_COMPACT = _env("AUTO_COMPACT", 1, int)
COMPACT_TRIGGER_PCT = _env("COMPACT_TRIGGER_PCT", 85, int)   # compact once the prompt passes this % of the context
COMPACT_TARGET_PCT = _env("COMPACT_TARGET_PCT", 55, int)     # ...down to this % (room to grow before the next one)
# On mlx_vlm, compact already at the longest conversation its prefix cache can reuse between turns: every turn
# then starts in seconds instead of re-reading the whole conversation (minutes). 0 = only at the context limit.
COMPACT_FOR_CACHE = _env("COMPACT_FOR_CACHE", 1, int)
# Replies that run out of max_tokens while the model is still thinking reach the client cut off (see reply_budget.py).
REPLY_BUDGET_HINT = _env("REPLY_BUDGET_HINT", 1, int)      # tell the model how long a reply may be (system note)
THINKING_BUDGET_PCT = _env("THINKING_BUDGET_PCT", 75, int)  # mlx_vlm: end thinking after this % of max_tokens (0 = off)
MIN_ANSWER_TOKENS = _env("MIN_ANSWER_TOKENS", 1024, int)    # ...always leaving at least this many tokens for the answer
# Presets: {"<name>": {"model": ..., "system_prompt": ..., "temperature": ..., ...}} used like model names (presets.py).
PRESETS = presets_mod.Presets(_CONFIG.get("presets"))
# Optional API keys {"<key>": "<label>"} (a list of keys works too). Empty = open, as before.
_KEYS_RAW = _CONFIG.get("api_keys") or {}
if os.environ.get("LLM_SERVER_API_KEYS"):
    _KEYS_RAW = [k.strip() for k in os.environ["LLM_SERVER_API_KEYS"].split(",") if k.strip()]
# {"<key>": "<label>"} or {"<key>": {"label": "ci-bot", "rpm": 30}}: rpm = most requests per minute for that key.
API_KEYS, KEY_LIMITS = {}, {}
for _i, (_k, _v) in enumerate(_KEYS_RAW.items() if isinstance(_KEYS_RAW, dict) else ((k, None) for k in _KEYS_RAW)):
    _label = (_v.get("label") if isinstance(_v, dict) else _v) or f"key {_i + 1}"
    API_KEYS[str(_k)] = str(_label)
    if isinstance(_v, dict) and _v.get("rpm"):
        KEY_LIMITS[str(_label)] = int(_v["rpm"])


def rotate_log(path, max_bytes=None):
    """Keep a log that a child process appends to below max_bytes: copy it to <path>.1 and empty it in place
    (the child keeps writing to the same, now short, file). Readers that track an offset reset when the
    file is shorter than their position (see _scan_new_log)."""
    max_bytes = CHILD_LOG_MAX_BYTES if max_bytes is None else max_bytes
    try:
        if max_bytes <= 0 or os.path.getsize(path) <= max_bytes:
            return False
        for i in range(LOG_KEEP - 1, 0, -1):
            if os.path.exists(f"{path}.{i}"):
                os.replace(f"{path}.{i}", f"{path}.{i + 1}")
        shutil.copyfile(path, path + ".1")
        with open(path, "r+b") as f:
            f.truncate(0)
        return True
    except OSError:
        return False


def kv_bits_for(model):
    raw = _KV_BITS_RAW
    if isinstance(raw, dict):
        raw = raw.get(model, raw.get(resolve_model(model), 0))
    try:
        return float(raw or 0)
    except (TypeError, ValueError):
        return 0.0
_CACHE_RE = re.compile(r"Prompt Cache: (\d+) sequences, ([\d.]+) GB")
_TOKEN_RE = re.compile(rb'"(?:content|reasoning|reasoning_content)"\s*:\s*"[^"]')  # an SSE event carrying text
os.makedirs(DATA_DIR, exist_ok=True)

store = usage_store.UsageStore(DB_PATH)
# The default model can be changed from the dashboard (saved in models.json); "default_model" in
# config.json is only the starting value.
catalog = model_catalog.ModelCatalog(os.path.join(DATA_DIR, "models.json"), DEFAULT_MODEL, MODEL_ALIASES,
                                     python=MLX_PYTHON, downloader=_env("DOWNLOADER", None))


def page_html(name="dashboard.html"):
    """A page next to this file (dashboard.html, chat.html), read fresh so edits show without a restart."""
    try:
        with open(os.path.join(HERE, name), "rb") as f:
            return f.read()
    except OSError:
        return f"<h1>{name} not found next to server.py</h1>".encode()


def dashboard_html():
    return page_html("dashboard.html")


class RemoteRegistry:
    """Other machines on the network running their own OpenAI-compatible
    server (typically another mlx_lm.server). These are forwarded to
    directly with no local busy/idle bookkeeping -- the remote machine
    manages its own memory and concurrency."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.RLock()
        self.remotes = {}
        self._load()

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path) as f:
                data = json.load(f)
            with self.lock:
                self.remotes = {m["name"]: m for m in data.get("remotes", [])}
        except (json.JSONDecodeError, OSError, KeyError):
            pass

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"remotes": list(self.remotes.values())}, f, indent=2)
        os.replace(tmp, self.path)

    def list(self):
        with self.lock:
            return list(self.remotes.values())

    def get(self, name):
        with self.lock:
            return self.remotes.get(name)

    def add(self, name, host, port, model=None):
        with self.lock:
            self.remotes[name] = {"name": name, "host": host, "port": int(port), "model": model or None}
            self._save()

    def remove(self, name):
        with self.lock:
            existed = self.remotes.pop(name, None) is not None
            if existed:
                self._save()
            return existed


remotes = RemoteRegistry(REMOTES_PATH)


# ============================================================================ companion models
# Small models kept loaded beside the main model, each on its own mlx_lm.server (ports UPSTREAM_PORT+1, +2, ...).
# Meant for a tiny model (~0.5-1B) that answers quick decisions instantly while the big model is busy: it never
# takes part in model switching and has its own concurrency. "companion_models" in config.json (or
# LLM_SERVER_COMPANION_MODELS, comma-separated).
_COMP_RAW = os.environ.get("LLM_SERVER_COMPANION_MODELS")
COMPANION_MODELS = ([m.strip() for m in _COMP_RAW.split(",") if m.strip()] if _COMP_RAW is not None
                    else list(_CONFIG.get("companion_models") or []))
COMPANION_BASE_PORT = _env("COMPANION_BASE_PORT", UPSTREAM_PORT + 1, int)
COMPANION_CONCURRENCY = _env("COMPANION_CONCURRENCY", 4, int)          # parallel generations per companion
COMPANION_MAX_TOKENS = _env("COMPANION_MAX_TOKENS", 2048, int)
COMPANION_CACHE_BYTES = _env("COMPANION_CACHE_BYTES", 512 * 1024 ** 2, int)  # its prompt cache stays small
# Translation companions (e.g. TranslateGemma, detected from its chat template): when the request names no languages
# and the text has no "Translate to X:" instruction, translate between these two (detected source -> the other one).
TRANSLATE_DEFAULT_PAIR = tuple((_env("TRANSLATE_DEFAULT_PAIR", "en,fi") + ",fi").split(",")[:2])


class Companion:
    """One always-loaded small model on its own mlx_lm.server child, restarted with backoff if it dies."""

    def __init__(self, model, port):
        self.model, self.port = model, port
        self.url = f"http://{UPSTREAM_HOST}:{port}"
        self.lock = threading.Lock()
        self.state = "stopped"      # stopped | starting | ready | not_downloaded | failed
        self.proc = None
        self.error = None
        self.restarts = 0
        self.in_flight = 0
        self.requests = 0
        self.ready_at = 0.0
        self.translator = False     # a translation model with a language-code chat template (see translation.py)
        self._fails = 0
        self._shutdown = False
        slug = re.sub(r"[^A-Za-z0-9]+", "-", model).strip("-")[-60:]
        self.log_path = os.path.join(os.path.dirname(CHILD_LOG_PATH), f"companion-{slug}.log")

    def status(self):
        with self.lock:
            return {"id": self.model, "state": self.state, "port": self.port, "error": self.error,
                    "translator": self.translator,
                    "restarts": self.restarts, "in_flight": self.in_flight, "requests": self.requests,
                    "ready_since": int(self.ready_at) if self.state == "ready" else None}

    def start(self):
        threading.Thread(target=self._run, daemon=True, name=f"companion-{self.port}").start()

    def _set(self, state, error=None):
        with self.lock:
            self.state, self.error = state, error
            if state == "ready":
                self.ready_at = time.time()

    def _run(self):
        kill_stale_upstream(self.port)
        while not self._shutdown:
            try:
                if REQUIRE_DOWNLOADED and not (os.path.isdir(self.model)
                                               or model_catalog.local_model_info(self.model)["downloaded"]):
                    self._set("not_downloaded", "download it on the dashboard (Models)")
                    time.sleep(60)
                    continue
                proc = self.proc
                if proc is None or proc.poll() is not None:
                    if proc is not None:
                        with self.lock:
                            self.restarts += 1
                        store.log_event("restart", f"companion {self.model} exited (code {proc.returncode}); restarting")
                    self._spawn()
                    self._fails = 0
                    store.log_event("ready", f"companion {self.model} ready on port {self.port}")
                rotate_log(self.log_path)
                time.sleep(SUPERVISE_INTERVAL)
            except Exception as e:  # noqa: BLE001  (the supervisor must never die)
                self._kill()
                self._fails += 1
                self._set("failed", str(e)[:300])
                delay = min(BACKOFF_CAP, 5 * 2 ** min(self._fails, 6))
                store.log_event("error", f"companion {self.model} failed to start: {str(e)[:200]} (retry in {delay}s)")
                for _ in range(int(delay * 10)):
                    if self._shutdown:
                        return
                    time.sleep(0.1)

    def _spawn(self):
        self._set("starting")
        cmd = [MLX_SERVER_BIN, "--model", self.model, "--host", UPSTREAM_HOST, "--port", str(self.port),
               "--decode-concurrency", str(COMPANION_CONCURRENCY), "--prompt-concurrency", "2",
               "--prompt-cache-bytes", str(COMPANION_CACHE_BYTES), "--max-tokens", str(COMPANION_MAX_TOKENS)]
        if MODEL_SAMPLING_DEFAULTS:
            for flag, value in mlx_profile.read_generation_defaults(self.model).items():
                cmd += [flag, value]
        snap = self.model if os.path.isdir(self.model) else model_catalog._snapshot(self.model)
        self.translator = bool(snap) and translation.is_translation_model(snap)
        if self.translator:
            # Its own template refuses plain messages; translation.py writes the same prompt into a plain message.
            cmd += ["--chat-template", translation.PLAIN_GEMMA_TEMPLATE]
        log = open(self.log_path, "a", buffering=1)
        try:
            proc = subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True)
        finally:
            log.close()
        with self.lock:
            self.proc = proc
        deadline = time.time() + LOAD_TIMEOUT
        while time.time() < deadline:
            if self._shutdown:
                raise RuntimeError("stopped while starting")
            if proc.poll() is not None:
                raise RuntimeError(f"mlx_lm.server exited early (code {proc.returncode}), see {self.log_path}")
            try:
                req = urllib.request.Request(
                    f"{self.url}/v1/chat/completions",
                    data=json.dumps({"model": self.model, "messages": [{"role": "user", "content": "hi"}],
                                     "max_tokens": 1}).encode(),
                    headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=30) as resp:
                    if "choices" in json.loads(resp.read()):
                        self._set("ready")
                        return
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"failed to load: HTTP {e.code} {e.read().decode(errors='replace')[:200]}")
            except (urllib.error.URLError, socket.timeout, ConnectionError, http.client.HTTPException, ValueError):
                time.sleep(0.5)
        raise RuntimeError("timed out loading")

    def _kill(self):
        with self.lock:
            proc, self.proc = self.proc, None
        if proc is None:
            return
        for sig, wait in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.wait(timeout=wait)
                return
            except subprocess.TimeoutExpired:
                continue

    def begin(self):
        with self.lock:
            self.in_flight += 1
            self.requests += 1

    def end(self):
        with self.lock:
            self.in_flight = max(0, self.in_flight - 1)

    def shutdown(self):
        self._shutdown = True
        self._kill()
        self._set("stopped")


class Companions:
    def __init__(self, models):
        self.items = {}
        for i, m in enumerate(models):
            real = MODEL_ALIASES.get(m.strip().lower(), m.strip())
            if real not in self.items:
                self.items[real] = Companion(real, COMPANION_BASE_PORT + len(self.items))

    def get(self, name):
        """The companion serving a requested model name (repo id or alias), else None."""
        if not name:
            return None
        return self.items.get(name) or self.items.get(MODEL_ALIASES.get(name.strip().lower(), ""))

    def start(self):
        for c in self.items.values():
            c.start()

    def status(self):
        return [c.status() for c in self.items.values()]

    def ready_ids(self):
        return [c.model for c in self.items.values() if c.state == "ready"]

    def reserved_bytes(self):
        """GPU memory the companions need (weights + their small prompt cache + working memory), kept out of the
        main model's budget so the two never compete for the same memory."""
        total = 0
        for c in self.items.values():
            weights = _dir_size(c.model) if os.path.isdir(c.model) else model_catalog.local_model_info(c.model)["size_bytes"]
            total += (weights or 0) + COMPANION_CACHE_BYTES + 256 * 1024 ** 2
        return total

    def shutdown(self):
        for c in self.items.values():
            c.shutdown()


companions = Companions(COMPANION_MODELS)

class FifoGate:
    """Lets exactly one local generation run at a time, strictly in arrival order.

    Requests wait here (inside the proxy) instead of piling up inside mlx_lm.server, so a crash
    only ever affects the one request being served, and a client that hangs up while queued is
    dropped without ever costing a generation."""

    def __init__(self):
        self.cond = threading.Condition()
        self.next_ticket = 0
        self.serving = 0
        self.waiting = 0
        self.skipped = set()

    def acquire(self, abort=None, poll=2.0):
        """Block for our turn. Returns True when it's our turn, False if abort() said to give up."""
        with self.cond:
            ticket = self.next_ticket
            self.next_ticket += 1
            self.waiting += 1
            try:
                while ticket != self.serving:
                    self.cond.wait(poll)
                    if ticket != self.serving and abort is not None and abort():
                        self.skipped.add(ticket)
                        return False
                return True
            finally:
                self.waiting -= 1

    def try_acquire(self):
        """Take the gate only if nobody is running or waiting."""
        with self.cond:
            if self.serving == self.next_ticket:
                self.next_ticket += 1
                return True
            return False

    def release(self):
        with self.cond:
            self.serving += 1
            while self.serving in self.skipped:
                self.skipped.discard(self.serving)
                self.serving += 1
            self.cond.notify_all()


gate = FifoGate()


class CapacityGate:
    """Admits several requests at once, but only while they fit.

    A request reserves (prompt + expected reply) tokens of the context budget, which is what its KV
    cache will cost in memory. It is admitted if nothing else is running (a lone request is always
    allowed -- the per-request limits already guarantee it fits), or if there is a free slot, the
    reservations still fit in the budget and the model's memory is not already near the GPU limit.
    Otherwise the caller is told to come back later; nobody waits in a queue."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active = []   # reserved tokens of each running request

    def try_admit(self, cost, budget, max_concurrent, pressure):
        with self.lock:
            if self.active and (len(self.active) >= max_concurrent or pressure
                                or sum(self.active) + cost > budget):
                return False
            self.active.append(cost)
            return True

    def release(self, cost):
        with self.lock:
            try:
                self.active.remove(cost)
            except ValueError:
                pass

    @property
    def running(self):
        with self.lock:
            return len(self.active)


capacity = CapacityGate()
compactor = compaction.Compactor(trigger=COMPACT_TRIGGER_PCT / 100.0, target=COMPACT_TARGET_PCT / 100.0)


class KeepAwake:
    """Holds a macOS 'no idle sleep' assertion while requests are running or queued (and for a
    grace period after), so an overnight job isn't cut off by the Mac going to sleep. Uses
    `caffeinate -w <server pid>` so the assertion disappears if the server itself dies."""

    def __init__(self):
        self.proc = None

    def update(self, busy, idle_seconds):
        if sys.platform != "darwin" or not KEEP_AWAKE:
            return
        if busy or idle_seconds < KEEP_AWAKE_GRACE:
            if self.proc is None or self.proc.poll() is not None:
                try:
                    self.proc = subprocess.Popen(["caffeinate", "-i", "-m", "-w", str(os.getpid())],
                                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except OSError:
                    self.proc = None
        elif self.proc is not None:
            try:
                self.proc.terminate()
            except OSError:
                pass
            self.proc = None

    def stop(self):
        self.update(False, 10 ** 9)


def client_gone(sock):
    """True if the client closed its end of the connection (used while queued)."""
    try:
        readable, _, _ = select.select([sock], [], [], 0)
        if readable:
            return sock.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True
    return False


def kill_stale_upstream(port=None):
    """A previous proxy that was killed can leave its mlx_lm.server orphaned on our port. Stop it."""
    port = port or UPSTREAM_PORT
    try:
        out = subprocess.run(["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"],
                             capture_output=True, text=True, timeout=10).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return
    for pid in out:
        try:
            cmd = subprocess.run(["ps", "-o", "command=", "-p", pid], capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        if not any(s in cmd for s in ("mlx_lm", "mlx_vlm", "fake_mlx", "fake_vlm")):
            continue
        try:
            os.kill(int(pid), signal.SIGCONT)  # it may have been paused by a throttle when the old proxy died
            os.kill(int(pid), signal.SIGTERM)
            for _ in range(50):
                time.sleep(0.2)
                try:
                    os.kill(int(pid), 0)
                except OSError:
                    break
            else:
                os.kill(int(pid), signal.SIGKILL)
        except (OSError, ValueError):
            pass


class ModelManager:
    """Owns the local mlx_lm.server child and keeps it healthy.

    * desired_model is what should be running. A supervisor thread restarts the child whenever it
      dies or wedges, with backoff, until the user explicitly unloads it.
    * Start-up and restarts run in a background thread, so status/dashboard never block on a model
      load and requests simply wait (up to RECOVERY_WAIT) for the model to be ready again.
    * Memory settings (context limit, prompt cache, prefill step) come from mlx_profile and shrink
      after out-of-memory crashes.
    * Still enforces one local model at a time, with the idle rule before switching models."""

    def __init__(self):
        self.parallel = str(DRAFTER_MODE).lower() in ("off", "parallel", "0", "false")
        self.mode_pending = None   # "single" | "parallel": applied as soon as no request is running
        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.start_lock = threading.Lock()
        self.state = "stopped"          # stopped | starting | ready
        self.desired_model = None
        self.current_model = None
        self.desired_backend = "lm"     # lm = mlx_lm.server (text) | vlm = mlx_vlm.server (images)
        self.current_backend = None
        self.proc = None
        self.epoch = 0
        self.in_flight = 0
        self.last_activity = 0.0
        self.last_log_activity = 0.0
        self.started_at = 0.0
        self.ready_at = 0.0
        self.restarts = 0
        self.fail_count = 0
        self.last_event = None
        self.profile = None             # limits of the running model (status, dashboard)
        self.profile_key = None
        self._profiles = {}             # (model, safety, backend) -> profile
        self.context_caps = {}          # (model, backend) -> lower context limit learned from refusals
        self.oom_caps = {}              # (model, backend) -> limit learned from a GPU out-of-memory (kept across restarts)
        self.hw = None
        self._scan_pos = 0
        self._fatal_text = ""
        self._shutdown = False
        self._supervisor = None
        self._last_canary = time.time()
        self._last_recover_check = 0.0
        self._last_sample = 0.0
        self.cache_gb = None
        self.cache_stats = None        # mlx_vlm.server prefix cache: hits, reused tokens (fast mode)
        self._last_cache_poll = 0.0
        self.footprint = None
        self.weights_bytes = None
        self.awake = KeepAwake()
        self.astate = mlx_profile.AdaptiveState(ADAPTIVE_PATH)
        os.makedirs(os.path.dirname(CHILD_LOG_PATH), exist_ok=True)
        rotate_log(CHILD_LOG_PATH)
        self._last_rotate_check = time.time()
        self.log_fh = open(CHILD_LOG_PATH, "a", buffering=1)

    # ------------------------------------------------------------------ helpers
    def _log(self, msg):
        try:
            self.log_fh.write(f"[{datetime.datetime.now().isoformat()}] {msg}\n")
        except (OSError, ValueError):
            pass

    def _event(self, msg, kind="info"):
        self.last_event = {"ts": int(time.time()), "text": msg}
        self._log(msg)
        store.log_event(kind, msg)

    def _log_size(self):
        try:
            return os.path.getsize(CHILD_LOG_PATH)
        except OSError:
            return 0

    def status(self):
        with self.lock:
            running = self.proc is not None and self.proc.poll() is None
            p = self.profile or {}
            return {
                "name": MACHINE_NAME,
                "state": self.state,
                "current_model": self.current_model,
                "desired_model": self.desired_model,
                "backend": self.current_backend if self.current_model else None,
                "vision_available": bool(VISION_MODE and os.path.exists(VISION_SERVER_BIN)),
                "speculative": bool(self.current_model and self.current_backend == "vlm" and self.drafter(self.current_model)),
                "vlm_only": bool(self.current_model and self.current_backend == "vlm" and not self.configured_drafter(self.current_model)
                                 and self.needs_vlm(self.current_model)),
                "serving_mode": "parallel" if self.parallel else "single",
                "serving_mode_pending": self.mode_pending,
                "serving_modes": bool(self.current_model and self.configured_drafter(self.current_model)),
                "in_flight": self.in_flight,
                "queued": gate.waiting,
                "idle_seconds": (time.time() - self.last_activity) if self.current_model else None,
                "running": running,
                "restarts": self.restarts,
                "uptime_seconds": (time.time() - self.ready_at) if self.state == "ready" else None,
                "last_event": self.last_event,
                "max_context_tokens": p.get("max_context_tokens"),
                "reuse_context_tokens": p.get("reuse_context_tokens"),
                "prompt_cache_gib": round(p["prompt_cache_bytes"] / 1024 ** 3, 2) if p else None,
                "safety": self.astate.safety,
                "gpu_limit_gib": round(self.hw["gpu_limit"] / 1024 ** 3, 2) if self.hw else None,
                "weights_gib": round(self.weights_bytes / 1024 ** 3, 2) if self.weights_bytes else None,
                "footprint_gib": round(self.footprint / 1024 ** 3, 2) if self.footprint else None,
                "prompt_cache_used_gib": self.cache_gb,
                "prompt_cache_stats": self.cache_stats if self.current_backend == "vlm" else None,
                "ready_since": int(self.ready_at) if self.state == "ready" and self.ready_at else None,
            }

    # ------------------------------------------------------------------ profile
    def _hardware(self, refresh=False):
        if refresh and not os.environ.get("LLM_SERVER_PROFILE_JSON"):
            self.hw = None  # re-read the GPU limit: it can change while we run (iogpu.wired_limit_mb)
        if self.hw is None:
            raw = os.environ.get("LLM_SERVER_PROFILE_JSON")
            if raw:
                self.hw = json.loads(raw)["hw"]
            else:
                self.hw = mlx_profile.detect_hardware(MLX_PYTHON)
                if MAX_GPU_GIB > 0 and self.hw["gpu_limit"] > MAX_GPU_GIB * 1024 ** 3:
                    # Leave the rest of RAM for the user's own apps (meetings, browser, IDE).
                    self.hw = dict(self.hw, gpu_limit=int(MAX_GPU_GIB * 1024 ** 3), capped=True)
                self._log(f"hardware: {self.hw}")
        return self.hw

    def get_profile(self, model, refresh=False, backend=None):
        """Memory limits for `model` on `backend` (default: the backend it runs / would run on)."""
        model = resolve_model(model)
        if backend is None:
            with self.lock:
                running = model == self.current_model and self.current_backend
                backend = self.current_backend if running else None
            backend = backend or self.backend_for(model)
        key = (model, self.astate.safety, backend)
        with self.lock:
            cached = self._profiles.get(key)
        if cached is not None and not refresh:
            return self._capped(model, backend, cached)
        hw = self._hardware(refresh)
        raw = os.environ.get("LLM_SERVER_PROFILE_JSON")
        info = json.loads(raw)["model"] if raw else mlx_profile.inspect_model(model, hw["gpu_limit"])
        drafter = self.drafter(model) if backend == "vlm" else None
        profile = mlx_profile.compute_profile(
            hw, info, self.astate.safety,
            apc=backend == "vlm" and bool(VLM_PREFIX_CACHE),
            kv_bits=kv_bits_for(model) if backend == "vlm" else 0,
            extra_bytes=(_dir_size(drafter["path"]) if drafter else 0) + companions.reserved_bytes(),
            apc_reserve=int(APC_RESERVE_GIB * 1024 ** 3))
        with self.lock:
            self._profiles[key] = profile
            if refresh:
                self.context_caps.pop((model, backend), None)  # a fresh start: forget refusals seen before
                self.profile, self.profile_key = self._capped(model, backend, profile), key  # GPU-OOM limits stay
                self.weights_bytes = info.get("weights_bytes")
        if refresh:
            self._log(f"profile for {model} on {backend}: {profile} (model: {info})")
            if not profile["fits"]:
                self._log("WARNING: this model barely fits in GPU memory; running with minimum limits")
        return self._capped(model, backend, profile)

    def context_length(self, model):
        """Context window (tokens) this machine gives `model` on its usual backend; None if unknown yet."""
        if self.hw is None and not os.environ.get("LLM_SERVER_PROFILE_JSON"):
            return None  # don't block a /v1/models call on hardware detection
        try:
            model = resolve_model(model)
            # Text requests run on the model's usual backend; that is the limit clients should plan for.
            return self.get_profile(model, backend=self.backend_for(model))["max_context_tokens"]
        except Exception:  # noqa: BLE001 (best effort: never break the model list)
            return None

    def _capped(self, model, backend, profile):
        caps = [c for c in (self.context_caps.get((model, backend)), self.oom_caps.get((model, backend))) if c]
        cap = min(caps) if caps else None
        if not cap or cap >= profile["max_context_tokens"]:
            return profile
        return dict(profile, max_context_tokens=cap, default_max_tokens=min(profile["default_max_tokens"], max(1024, cap // 2)))

    def note_context_refusal(self, model, backend, tokens, gpu_oom=False):
        """The model server refused a prompt of `tokens` for lack of memory although our profile said it
        fits (e.g. other apps are using RAM). Lower the limit until the model is restarted.
        gpu_oom: the GPU itself ran out of memory reading the prompt. That limit is kept across model restarts
        (until this server restarts), because the restart that follows would otherwise forget it."""
        model = resolve_model(model)
        cap = max(4096, int(tokens * 0.92) // 1024 * 1024)
        caps = self.oom_caps if gpu_oom else self.context_caps
        with self.lock:
            old = caps.get((model, backend))
            if old and old <= cap:
                return old
            caps[(model, backend)] = cap
            if self.profile is not None and self.profile_key and self.profile_key[0] == model:
                self.profile = dict(self.profile, max_context_tokens=min(self.profile["max_context_tokens"], cap))
        if gpu_oom:
            self._event(f"{model}: the GPU ran out of memory on a {tokens}-token prompt; context limit lowered to "
                        f"{cap} tokens (until this server restarts)", "warn")
        else:
            self._event(f"{model}: the model server refused a {tokens}-token prompt for lack of memory; "
                        f"context limit lowered to {cap} tokens until the next restart", "warn")
        return cap

    def reset_prefix_cache(self):
        """Free mlx_vlm.server's prefix cache (makes room for a big prompt). Best effort."""
        if self.current_backend != "vlm":
            return False
        try:
            req = urllib.request.Request(f"{UPSTREAM}/v1/cache/reset", data=b"{}", method="POST",
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                r.read()
            return True
        except (urllib.error.URLError, OSError, http.client.HTTPException):
            return False

    # ---------------------------------------------------------- child process
    def _kill_child(self):
        with self.lock:
            proc, self.proc = self.proc, None
        if proc is None:
            return
        perf.resume()  # a paused (throttled) process can't act on SIGTERM
        for sig, wait in ((signal.SIGTERM, 15), (signal.SIGKILL, 10)):
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.wait(timeout=wait)
                return
            except subprocess.TimeoutExpired:
                continue

    def is_downloaded(self, model):
        """Complete model files in the HF cache (a local folder path counts too)."""
        model = resolve_model(model)
        return os.path.isdir(model) or model_catalog.local_model_info(model)["downloaded"]

    def is_translator(self, model):
        """A translation model whose own chat template wants language codes (TranslateGemma): see translation.py."""
        model = resolve_model(model)
        cache = self.__dict__.setdefault("_translator_cache", {})
        if model not in cache:
            snap = model if os.path.isdir(model) else model_catalog._snapshot(model)
            cache[model] = bool(snap) and translation.is_translation_model(snap)
        return cache[model]

    def drafter(self, model):
        """The drafter in use for a model: the configured one, unless running in parallel mode."""
        return None if self.parallel else self.configured_drafter(model)

    def reasoning_efforts(self, model):
        """Reasoning levels the model's chat template accepts (None = any / not used)."""
        return self.thinking_info(model)["efforts"]

    def thinking_info(self, model):
        """What the model's chat template offers for thinking (reasoning.describe). Read from the template of
        whatever model is installed, so a new model (or a new download of one) brings its own levels; cached
        per snapshot folder and template file time."""
        model = resolve_model(model)
        snap = model if os.path.isdir(model) else model_catalog._snapshot(model)
        stamp = None
        for name in ("chat_template.jinja", "tokenizer_config.json"):
            try:
                stamp = os.path.getmtime(os.path.join(snap, name)) if snap else None
                break
            except OSError:
                continue
        key = (model, snap, stamp)
        cache = self.__dict__.setdefault("_thinking_cache", {})
        if key not in cache:
            cache[key] = reasoning.describe(reasoning.template_text(snap))
        return cache[key]

    def request_mode(self, mode):
        """Ask for "single" (drafter, one request at a time) or "parallel" (no drafter, MAX_CONCURRENT at once).
        The model restarts (~20-40 s) as soon as no request is running; callers meanwhile wait for it."""
        with self.lock:
            if (mode == "parallel") == self.parallel and self.mode_pending is None:
                return False
            self.mode_pending = None if (mode == "parallel") == self.parallel else mode
        self._maybe_apply_mode()
        return True

    def _maybe_apply_mode(self):
        with self.lock:
            if self.mode_pending is None or self.in_flight > 0 or self.state != "ready":
                return False
            self.parallel = self.mode_pending == "parallel"
            self.mode_pending = None
            mode = "parallel (no drafter)" if self.parallel else "single (with drafter)"
        self._event(f"serving mode: {mode}", kind="load")
        return self.restart(f"switch to {mode} serving", crash=False, kind="load")

    def configured_drafter(self, model):
        """The drafter for a model if one is configured and present on disk, else None."""
        d = DRAFT_MODELS.get(resolve_model(model)) or DRAFT_MODELS.get(model)
        if d and os.path.isfile(os.path.join(d["path"], "config.json")) and os.path.exists(VISION_SERVER_BIN):
            return d
        return None

    def needs_vlm(self, model):
        """The model must run on mlx_vlm.server even for text: it has a drafter, or mlx-lm can't load it."""
        return bool(self.configured_drafter(model)) or (os.path.exists(VISION_SERVER_BIN) and not lm_can_load(model))

    def backend_for(self, model, vision=False):
        """lm = mlx_lm.server; vlm = mlx_vlm.server (needed for images, for speculative decoding, and for
        architectures only mlx-vlm knows)."""
        return "vlm" if vision or self.needs_vlm(model) else "lm"

    def supports_vision(self, model):
        """Whether the model has a vision encoder (its config.json has a vision_config)."""
        raw = os.environ.get("LLM_SERVER_PROFILE_JSON")
        if raw:
            return bool(json.loads(raw)["model"].get("vision"))
        return mlx_profile.is_vision_model(resolve_model(model))

    def _spawn(self, model, backend="lm"):
        """Start the child and wait until it can really answer a request. Raises on failure."""
        model = resolve_model(model)
        profile = self.get_profile(model, refresh=True, backend=backend)
        # The model is fully downloaded (checked before), so skip the Hugging Face revision check on every load.
        # Only for the model server: downloads started from the dashboard still need the network.
        env = dict(os.environ, HF_HUB_OFFLINE="1") if REQUIRE_DOWNLOADED and HF_OFFLINE and "HF_HUB_OFFLINE" not in os.environ else None
        if backend == "vlm":
            # mlx_vlm.server: same weights, OpenAI-compatible, understands image content parts.
            # It has no prompt-cache size options (the idle switch back to text frees its memory)
            # and it ignores generation_config.json, so sampling defaults are added per request.
            cmd = [VISION_SERVER_BIN, "--model", model, "--host", UPSTREAM_HOST, "--port", str(UPSTREAM_PORT),
                   "--max-num-seqs", str(1 if self.drafter(model) else (MAX_CONCURRENT if REJECT_WHEN_BUSY else 1)),
                   "--prefill-step-size", str(profile["prefill_step_size"]),
                   "--max-tokens", str(profile["default_max_tokens"]),
                   "--max-pixels", str(VISION_MAX_PIXELS)]
            if VISION_THINKING:
                cmd.append("--enable-thinking")
            # mlx_vlm gives up after 600 s without a token by default; reading a 150k+ token prompt takes longer.
            env = dict(env or os.environ, MLX_VLM_MAX_PIXELS=str(VISION_MAX_PIXELS),
                       MLX_VLM_TOKEN_QUEUE_TIMEOUT=str(STALL_SECONDS),
                       # A progress line every N tokens (default 10) was ~70% of the log. Keep some: the hang
                       # check counts log activity.
                       MLX_VLM_LOG_PROGRESS_INTERVAL=str(VLM_LOG_PROGRESS_INTERVAL))
            drafter = self.drafter(model)
            if drafter:
                cmd += ["--draft-model", drafter["path"], "--draft-kind", drafter["kind"]]
                self._log(f"speculative decoding with {drafter['kind']} drafter {drafter['path']}")
            kv_bits = kv_bits_for(model)
            if kv_bits:
                cmd += ["--kv-bits", f"{kv_bits:g}"]
                self._log(f"KV cache quantized to {kv_bits:g} bits")
            if VLM_PREFIX_CACHE:
                # Reuse the KV cache of a conversation's earlier turns (agents resend the whole history), in
                # memory only. The budget holds a whole max-length conversation (otherwise long ones are never
                # reused and every turn re-reads everything); idle entries are evicted when a prompt needs room.
                env.update(APC_ENABLED="1", APC_DISK_ENABLED="0",
                           APC_MEMORY_MAX_GB=f"{max(profile['prompt_cache_bytes'], 256 * 1024 ** 2) / 1024 ** 3:.2f}",
                           APC_MEMORY_RESERVE_GB=f"{profile['apc_reserve_bytes'] / 1024 ** 3:.2f}")
        else:
            cmd = [
                MLX_SERVER_BIN, "--model", model, "--host", UPSTREAM_HOST, "--port", str(UPSTREAM_PORT),
                # One prompt / one generation at a time: concurrent long-context requests each hold
                # their own KV cache and are what pushed the GPU over its memory limit.
                "--prompt-concurrency", "1", "--decode-concurrency", str(MAX_CONCURRENT if REJECT_WHEN_BUSY else 1),
                "--prompt-cache-bytes", str(profile["prompt_cache_bytes"]),
                "--prompt-cache-size", str(PROMPT_CACHE_SIZE),
                "--prefill-step-size", str(profile["prefill_step_size"]),
                "--max-tokens", str(profile["default_max_tokens"]),
            ]
            if MODEL_SAMPLING_DEFAULTS:
                sampling = mlx_profile.read_generation_defaults(model)
                for flag, value in sampling.items():
                    cmd += [flag, value]
                if sampling:
                    self._log(f"using the model's recommended sampling settings: {sampling}")
            if self.is_translator(model):
                cmd += ["--chat-template", translation.PLAIN_GEMMA_TEMPLATE]
                self._log(f"{model} is a translation model: plain chat template, requests rewritten by translation.py")
        server_name = "mlx_vlm.server" if backend == "vlm" else "mlx_lm.server"
        with self.lock:
            self._log(f"starting {model} on {server_name} (epoch {self.epoch})")
            self._scan_pos = self._log_size()
            self._fatal_text = ""
            self.proc = subprocess.Popen(cmd, stdout=self.log_fh, stderr=self.log_fh, start_new_session=True, env=env)
            self.current_model = model
            self.current_backend = backend
            self.started_at = self.last_activity = self.last_log_activity = time.time()
            self.cache_gb = None  # a fresh server starts with an empty prompt cache
            self.cache_stats = None
            proc = self.proc

        # Both servers open their port before the model has loaded (or failed to), so confirm
        # with a real one-token completion (mlx_vlm.server: after /health says model_ready).
        deadline = time.time() + LOAD_TIMEOUT
        port_open = False
        while time.time() < deadline:
            if self._shutdown or self.desired_model is None:
                raise RuntimeError("stopped while starting")
            if proc.poll() is not None:
                raise RuntimeError(f"{server_name} exited early loading {model} (code {proc.returncode}), see {CHILD_LOG_PATH}")
            if not port_open:
                try:
                    with socket.create_connection((UPSTREAM_HOST, UPSTREAM_PORT), timeout=1):
                        port_open = True
                except OSError:
                    time.sleep(0.5)
                    continue
            if backend == "vlm":
                try:
                    with urllib.request.urlopen(f"{UPSTREAM}/health", timeout=5) as resp:
                        health = json.loads(resp.read())
                except (urllib.error.URLError, socket.timeout, ConnectionError, http.client.HTTPException, ValueError):
                    time.sleep(1)
                    continue
                if health.get("preload_failures"):
                    raise RuntimeError(f"{model} failed to load on mlx_vlm.server: {str(health['preload_failures'])[:300]}")
                if not health.get("model_ready"):
                    time.sleep(1)
                    continue
            try:
                req = urllib.request.Request(
                    f"{UPSTREAM}/v1/chat/completions",
                    data=json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}],
                                     "max_tokens": 1}).encode(),
                    headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = json.loads(resp.read())
                if "choices" in body:
                    self._log(f"{model} is ready")
                    return
                raise RuntimeError(f"unexpected response while verifying {model}: {body}")
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")
                raise RuntimeError(f"{model} failed to load: HTTP {e.code} {detail[:300]}")
            except (urllib.error.URLError, socket.timeout, ConnectionError, http.client.HTTPException):
                time.sleep(1)
        raise RuntimeError(f"Timed out waiting for {model} to become ready")

    def _restart_worker(self, delay):
        with self.start_lock:
            with self.lock:
                model, backend = self.desired_model, self.desired_backend
                if model is None or self._shutdown:
                    self.state = "stopped"
                    self.cond.notify_all()
                    return
                self.state = "starting"
            self._kill_child()
            end = time.time() + delay
            while time.time() < end and not self._shutdown and self.desired_model is not None:
                time.sleep(0.2)
            try:
                self._spawn(model, backend)
                if self.desired_model != model:
                    raise RuntimeError("model changed while starting")
                with self.lock:
                    self.state = "ready"
                    self.ready_at = time.time()
                    self.cond.notify_all()
                mode = " with image support" if backend == "vlm" else ""
                self._event(f"model ready: {model}{mode} (loaded in {int(self.ready_at - self.started_at)}s)", kind="ready")
            except Exception as e:
                self._event(f"start failed: {e}", kind="error")
                self._kill_child()
                with self.lock:
                    self.state = "stopped"
                    self.current_model = None
                    self.current_backend = None
                    if backend == "vlm" and not self.needs_vlm(model):
                        self.desired_backend = "lm"  # don't keep retrying a vision server that can't start
                    self.fail_count += 1
                    fails = self.fail_count
                    self.cond.notify_all()
                if fails >= 3 and self.desired_model is not None:
                    if _looks_like_memory_trouble(str(e) + "\n" + _log_tail(CHILD_LOG_PATH)):
                        # Repeated failures to even start for lack of memory: back off on limits.
                        safety = self.astate.degrade()
                        self._event(f"{fails} failed starts in a row; reducing memory limits (safety={safety})",
                                    kind="degrade")
                    elif fails == 3:
                        # A setting or software problem (e.g. an option this model doesn't support): lowering the
                        # memory limits would not help and would stay saved. Say what is wrong instead.
                        self._event(f"{model} keeps failing to start (not a memory problem): {str(e)[:300]}",
                                    kind="error")

    def restart(self, reason, epoch=None, oom=False, crash=True, retry=False, kind=None):
        """Begin a background (re)start of the desired model. Idempotent per incident: a request
        that failed under an older epoch can't trigger a second restart. `retry` = re-attempt after
        a failed start (keeps the failure count so the backoff keeps growing)."""
        with self.lock:
            if epoch is not None and epoch != self.epoch:
                return False
            if self.desired_model is None or self._shutdown or self.state == "starting":
                return False
            self.epoch += 1
            self.state = "starting"
            quick = (time.time() - self.started_at) < QUICK_CRASH_SECONDS
            if retry:
                pass
            elif crash:
                self.restarts += 1
                self.fail_count = self.fail_count + 1 if quick else 0
            else:
                self.fail_count = 0
            fails = self.fail_count
            self._event(f"restarting ({reason})", kind=kind or ("restart" if crash else "load"))
        if crash and not retry:
            safety = self.astate.record_crash(oom, reason)
            if oom:
                self._event(f"out-of-memory crash: memory safety factor now {safety}", kind="oom")
        delay = 1.0 if fails <= 1 else min(BACKOFF_CAP, 2 ** fails)
        threading.Thread(target=self._restart_worker, args=(delay,), daemon=True).start()
        return True

    # ----------------------------------------------------------- health checks
    def _scan_new_log(self):
        """Read child output written since last time; remember fatal signatures (generation thread
        died / Metal error). Ignores the proxy's own '[timestamp] ...' lines."""
        try:
            size = os.path.getsize(CHILD_LOG_PATH)
            with self.lock:
                pos = self._scan_pos if self._scan_pos <= size else 0
            if size <= pos:
                return
            with open(CHILD_LOG_PATH, "rb") as f:
                f.seek(pos)
                data = f.read(min(size - pos, 4 * 1024 * 1024))
        except OSError:
            return
        text = data.decode("utf-8", errors="replace")
        for m in _CACHE_RE.finditer(text):
            self.cache_gb = float(m.group(2))  # last value wins: current prompt-cache size
        with self.lock:
            self._scan_pos = pos + len(data)
            self.last_log_activity = time.time()
            own = lambda line: line.startswith("[20") and "T" in line[:22]  # noqa: E731
            bad = [ln for ln in text.splitlines() if not own(ln) and mlx_profile.is_fatal_log_text(ln)]
            if bad:
                self._fatal_text += "\n".join(bad)[-4000:]

    def _take_fatal(self):
        with self.lock:
            text, self._fatal_text = self._fatal_text, ""
            return text

    def _probe_http(self, timeout=5):
        try:
            with urllib.request.urlopen(f"{UPSTREAM}/v1/models", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def upstream_failed(self, epoch, reason, force=False):
        """A forwarded request hit an upstream error. Restart only if the server is really unhealthy:
        a request failing for some other reason must never kill everyone else's generation."""
        with self.lock:
            if epoch != self.epoch or self.state != "ready":
                return
            proc = self.proc
        dead = proc is None or proc.poll() is not None
        self._scan_new_log()
        fatal = self._take_fatal()
        if not dead and not fatal and not force and self._probe_http():
            self._log(f"request failed ({reason}) but the server looks healthy; not restarting")
            return
        oom = mlx_profile.is_oom_log_text(fatal) or (dead and proc is not None and proc.returncode in (-9, -6))
        self.restart(f"{reason}; {'process exited' if dead else 'generation failed' if fatal else 'unresponsive'}",
                     epoch=epoch, oom=oom)

    def cancel_generation(self, epoch, reason):
        """Stop a generation nobody is waiting for any more. mlx_lm.server cannot abort a
        non-streaming generation, and an abandoned one (e.g. a client that timed out) can run for
        many minutes while everyone else queues behind it. Reloading the model takes seconds."""
        with self.lock:
            if epoch != self.epoch or self.state != "ready":
                return False
        return self.restart(reason, epoch=epoch, crash=False, kind="cancel")

    def _canary(self):
        """Tiny completion when idle. A server that looks alive but can't generate gets restarted."""
        with self.lock:
            model, epoch = self.current_model, self.epoch
        if not gate.try_acquire():
            return
        try:
            req = urllib.request.Request(
                f"{UPSTREAM}/v1/chat/completions",
                data=json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}],
                                 "max_tokens": 1}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=CANARY_TIMEOUT) as resp:
                json.loads(resp.read())
        except Exception as e:
            self.upstream_failed(epoch, f"health check failed: {e}", force=True)
        finally:
            gate.release()

    def _child_footprint(self):
        """Memory of the model process in bytes, including GPU memory (macOS `footprint`); ps RSS as a fallback."""
        with self.lock:
            proc = self.proc
        if proc is None or proc.poll() is not None:
            return None
        if sys.platform == "darwin":
            tmp = os.path.join(tempfile.gettempdir(), f"localllmserver-footprint-{os.getpid()}.json")
            try:
                subprocess.run(["footprint", "-j", tmp, str(proc.pid)], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=15, check=True)
                with open(tmp) as f:
                    return int(json.load(f)["total footprint"])
            except Exception:
                pass
        try:
            out = subprocess.run(["ps", "-o", "rss=", "-p", str(proc.pid)], capture_output=True, text=True, timeout=5).stdout.strip()
            return int(out) * 1024 if out else None
        except Exception:
            return None

    def _poll_vlm_cache(self):
        """mlx_vlm.server doesn't log its prefix-cache size like mlx_lm.server does; it has an endpoint instead."""
        try:
            with urllib.request.urlopen(f"{UPSTREAM}/v1/cache/stats", timeout=3) as r:
                data = json.loads(r.read())
        except Exception:
            return
        if not data.get("enabled"):
            return
        self.cache_gb = round((data.get("resident_bytes") or 0) / 1024 ** 3, 2)
        self.cache_stats = {"hits": data.get("lookups_hit"), "misses": data.get("lookups_miss"),
                            "reused_tokens": data.get("matched_tokens"), "hit_rate": data.get("token_hit_rate"),
                            "budget_gib": round((data.get("memory_max_bytes") or 0) / 1024 ** 3, 2) or None}

    def under_memory_pressure(self):
        """True when the model process already uses nearly all the GPU memory it may have."""
        fp, gpu = self.footprint, self.gpu_limit_bytes()
        return bool(fp and gpu and fp > gpu * MEMORY_PRESSURE_PCT / 100)

    def _sample(self, now):
        if now - self._last_sample < SAMPLE_INTERVAL:
            return
        self._last_sample = now
        with self.lock:
            state = self.state if self.desired_model is not None else "unloaded"
            in_flight = self.in_flight
        self.footprint = self._child_footprint() if state == "ready" else None
        store.log_sample(state, self.footprint, self.cache_gb, in_flight, gate.waiting)

    def gpu_limit_bytes(self):
        return self.hw["gpu_limit"] if self.hw else None

    def _supervise(self):
        while not self._shutdown:
            time.sleep(SUPERVISE_INTERVAL)
            try:
                self._supervise_once()
            except Exception as e:  # the watchdog itself must never die
                self._log(f"supervisor error: {e!r}")

    def _supervise_once(self):
        if self._maybe_apply_mode():  # a requested serving-mode switch, now that nothing runs
            return
        now = time.time()
        with self.lock:
            state, desired, proc, epoch = self.state, self.desired_model, self.proc, self.epoch
            busy = self.in_flight > 0 or gate.waiting > 0
            idle = now - self.last_activity
            last_seen = max(self.last_activity, self.last_log_activity)
        self.awake.update(busy, idle)
        self._sample(now)
        if now - self._last_rotate_check >= SUPERVISE_INTERVAL * 20:  # every ~60 s: the model server writes a line per request: keep its log bounded
            self._last_rotate_check = now
            rotate_log(CHILD_LOG_PATH)
        if desired is None:
            return
        if state == "stopped":
            self.restart("retrying after failed start", crash=False, retry=True)
            return
        if state != "ready":
            return
        if self.fail_count and now - self.ready_at > QUICK_CRASH_SECONDS:
            self.fail_count = 0  # stable again: forget earlier failures
        if proc is None or proc.poll() is not None:
            self._scan_new_log()
            fatal = self._take_fatal()
            oom = mlx_profile.is_oom_log_text(fatal) or (proc is not None and proc.returncode in (-9, -6))
            self.restart(f"server process exited (code {proc.returncode if proc else '?'})", epoch=epoch, oom=oom)
            return
        self._scan_new_log()
        # Every poll is a log line in the model server's log: often while busy, once a minute while idle.
        if self.current_backend == "vlm" and now - self._last_cache_poll > (10 if busy else 60):
            self._last_cache_poll = now
            self._poll_vlm_cache()
        fatal = self._take_fatal()
        if fatal:
            self.restart("generation thread died: " + fatal.strip().splitlines()[-1][:160], epoch=epoch,
                         oom=mlx_profile.is_oom_log_text(fatal))
            return
        if busy and self.in_flight > 0 and now - last_seen > STALL_SECONDS:
            self.restart(f"no output for {int(now - last_seen)}s during a request", epoch=epoch)
            return
        if (self.current_backend == "vlm" and not busy and idle > VISION_IDLE_SECONDS
                and not self.needs_vlm(self.current_model or "")):
            # Back to mlx_lm.server: it is the proven text path and releases the vision server's memory.
            with self.lock:
                self.desired_backend = "lm"
            self.restart(f"no image requests for {int(idle)}s: back to the text server", epoch=epoch,
                         crash=False, kind="load")
            return
        default = catalog.default()
        if (RETURN_TO_DEFAULT_SECONDS > 0 and not busy and idle > RETURN_TO_DEFAULT_SECONDS and default
                and self.current_model and self.current_model != default and catalog.is_enabled(default)
                and (not REQUIRE_DOWNLOADED or self.is_downloaded(default))):
            with self.lock:
                self.desired_model, self.desired_backend = default, self.backend_for(default)
            self.restart(f"{self.current_model} idle for {int(idle)}s: back to the default model {default}",
                         epoch=epoch, crash=False, kind="load")
            return
        if not busy and idle > CANARY_INTERVAL and now - self._last_canary > CANARY_INTERVAL:
            self._last_canary = now
            self._canary()
        # Only mlx_lm.server: mlx_vlm's prefix cache has its own memory budget and evicts by itself, so a restart
        # there would just throw away a warm cache (on a 64 GB Mac 75% of these restarts freed < 2 GiB).
        if (CACHE_IDLE_RESTART > 0 and not busy and idle > CACHE_IDLE_RESTART and self.current_backend == "lm"
                and self.cache_gb is not None and self.cache_gb >= CACHE_IDLE_MIN_GIB):
            # mlx_lm.server never expires or clears its prompt cache, so memory stays held after the
            # last request. A planned restart (about 10s to reload) is the only way to give it back.
            self.restart(f"idle {int(idle)}s: releasing {self.cache_gb:.1f} GiB of prompt cache",
                         epoch=epoch, crash=False)
            return
        if now - self._last_recover_check > 3600:
            self._last_recover_check = now
            if self.astate.maybe_recover():
                self._event(f"stable for a day: memory safety factor raised to {self.astate.safety} (applies at next restart)", kind="recover")

    # ------------------------------------------------------------- public API
    def start(self, model):
        with self.lock:
            self.desired_model = resolve_model(model)
            self.desired_backend = self.backend_for(self.desired_model)
            self.state = "starting"
            self.epoch += 1
        threading.Thread(target=self._restart_worker, args=(0,), daemon=True).start()
        self._supervisor = threading.Thread(target=self._supervise, daemon=True)
        self._supervisor.start()

    def ensure_model(self, requested_model, wait=0, vision=False, force=False):
        """Select/load a model. Returns (ok, error_message, kind) where kind is 'busy' (refused a
        model switch) or 'unavailable' (not ready in time). With wait>0, blocks until it's ready.
        vision=True: the request has images, so the model must be running on mlx_vlm.server (a text
        request is happy with either server)."""
        model = resolve_model(requested_model)
        self._maybe_apply_mode()  # a serving-mode switch waiting for a quiet moment goes first
        switch = False
        backend = self.backend_for(model, vision)
        with self.lock:
            if self.desired_model is None:
                self.desired_model, self.desired_backend = model, backend
                self.state = "stopped"
                switch = True
            elif self.desired_model != model:
                idle = time.time() - self.last_activity
                if self.in_flight > 0 or gate.waiting > 0:
                    return False, (f"Model '{self.current_model}' is currently processing a request; "
                                   f"refusing to load '{model}'. Try again once it's done."), "busy"
                eager = model in EAGER_SWITCH_MODELS or requested_model in EAGER_SWITCH_MODELS
                if idle < IDLE_SWITCH_SECONDS and not force and not eager:  # force: an explicit "load" from the dashboard
                    return False, (f"Model '{self.current_model}' was used {int(idle)}s ago "
                                   f"(needs {IDLE_SWITCH_SECONDS}s idle to switch); refusing to load '{model}'. "
                                   f"Try again in {int(IDLE_SWITCH_SECONDS - idle)}s."), "busy"
                self.desired_model, self.desired_backend = model, backend
                switch = True
            elif vision and self.desired_backend != "vlm":
                # Same model, but on the text-only server: reload it on the vision server (~10-20 s).
                # Never in the middle of someone else's generation.
                if self.in_flight > 0 or gate.waiting > 0:
                    return False, (f"This request has images, which needs '{model}' reloaded with image support, "
                                   "but it is busy with another request. Try again once it's done."), "busy"
                self.desired_backend = "vlm"
                switch = True
        if switch:
            reason = f"load {model}" + (" with image support" if vision else "")
            if not self.restart(reason, crash=False):
                # A start is already in progress: make sure it ends up on the new model.
                with self.lock:
                    self.desired_model = model
                    if vision:
                        self.desired_backend = "vlm"
        deadline = time.time() + wait
        with self.cond:
            while True:
                if self.state == "ready" and self.current_model == model and (not vision or self.current_backend == "vlm"):
                    return True, None, None
                if vision and self.desired_backend != "vlm":
                    return False, (f"The image server (mlx_vlm.server) could not start '{model}'; "
                                   f"see {CHILD_LOG_PATH}. Text requests still work."), "unavailable"
                remaining = deadline - time.time()
                if remaining <= 0:
                    return False, (f"Model '{model}' is not ready yet (state: {self.state}). "
                                   f"It is being started/recovered automatically; retry shortly."), "unavailable"
                self.cond.wait(min(remaining, 5))

    def mark_start(self):
        """Returns the current epoch, to pass to upstream_failed() if the request fails."""
        with self.lock:
            self.in_flight += 1
            self.last_activity = time.time()
            return self.epoch

    def touch(self):
        with self.lock:
            self.last_activity = time.time()

    def mark_done(self):
        with self.lock:
            self.in_flight = max(0, self.in_flight - 1)
            self.last_activity = time.time()
        self._maybe_apply_mode()

    def manual_stop(self):
        with self.lock:
            self.desired_model = None
            self.desired_backend = "lm"
            self.epoch += 1
            self.state = "stopped"
            self.current_model = None
            self.current_backend = None
            self.cond.notify_all()
        self._kill_child()
        self._event("model unloaded by request", kind="stop")

    def shutdown(self):
        self._shutdown = True
        with self.lock:
            self.desired_model = None
            self.state = "stopped"
            self.cond.notify_all()
        self._kill_child()
        self.awake.stop()

    def daily_check(self):
        """Scheduled reload: if the model was unloaded (e.g. via the dashboard), load the default again."""
        store.prune()
        if self.desired_model is None:
            self._event(f"daily check: no model loaded, loading {catalog.default()}", kind="daily")
            self.ensure_model(catalog.default(), wait=0)  # loads in the background; don't block the scheduler


manager = ModelManager()


_BIN_KEYS = ("server_bin", "vision_server_bin")


def _runtime_healthy():
    """For the check after a runtime update: (True, note) | (False, reason) | (None, reason) = not yet."""
    st = manager.status()
    if st["desired_model"] is None:
        return True, "no model loaded: only checked that the new version starts"
    if st["state"] != "ready":
        if manager.fail_count >= 2:
            return False, f"fatal: {st['desired_model']} failed to start with the new version ({st.get('last_event') or ''})"[:300]
        return None, "the model did not become ready in time"
    comp = companions.status()
    failed = [c["id"] for c in comp if c["state"] == "failed"]
    if failed:
        return False, "fatal: companion model failed to start: " + ", ".join(failed)
    if any(c["state"] != "ready" for c in comp):
        return None, "companion models did not become ready in time"
    try:
        req = urllib.request.Request(
            f"{UPSTREAM}/v1/chat/completions",
            data=json.dumps({"model": st["current_model"], "messages": [{"role": "user", "content": "Say OK."}],
                             "max_tokens": 8}).encode(), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=CANARY_TIMEOUT) as resp:
            if "choices" not in json.loads(resp.read()):
                return None, "the model's answer had no choices"
    except Exception as e:  # noqa: BLE001
        return None, f"test request failed: {e}"[:300]
    return True, f"{st['current_model']} answered on {st['backend']}"


def _uninstall_args(items=()):
    return ([sys.executable, os.path.join(HERE, "uninstall.py"), "--label", LAUNCHD_LABEL, "--data-dir", DATA_DIR,
             "--log-dir", LOG_DIR, "--folder-path", HERE] + (["--uv", UV_BIN] if UV_BIN else [])
            + ["--" + i for i in items])


def _uninstall_plan():
    out = subprocess.run(_uninstall_args() + ["--plan"], capture_output=True, text=True, timeout=120)
    return json.loads(out.stdout)


def _run_uninstall(items):
    time.sleep(0.5)  # let the answer go out
    manager._event("uninstalling LocalLLMServer: " + ", ".join(["service"] + list(items)), kind="stop")
    manager.shutdown()
    companions.shutdown()
    log = open(os.path.join(tempfile.gettempdir(), "localllmserver-uninstall.log"), "w")
    # Its own session: it outlives this server, which it stops (launchd bootout, then this process).
    subprocess.Popen(_uninstall_args(items) + ["--pid", str(os.getpid()), "--delay", "1"], stdout=log,
                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, cwd="/")


class ServerUpdater:
    """Updates this server's own files (server_update.py does the file work and the guard)."""

    def __init__(self):
        self.path = os.path.join(DATA_DIR, "server_update.json")
        self.backups = os.path.join(DATA_DIR, "server-backups")
        self.running = False
        self.phase = None
        self.error = None

    def state(self):
        s = server_update._load(self.path)
        for k, v in (("history", []), ("failed", []), ("latest", None), ("pending", None)):
            s.setdefault(k, v)
        return s

    def _save(self, s):
        os.makedirs(DATA_DIR, exist_ok=True)
        server_update._save(self.path, s)

    def status(self):
        s = self.state()
        latest = s.get("latest") or {}
        return {"version": VERSION, "repo": server_update.repo_name(SERVER_UPDATE_REPO) or SERVER_UPDATE_REPO or None, "latest": latest.get("version"),
                "source": latest.get("source"), "notes": latest.get("notes"),
                "update": server_update.is_newer(latest.get("version"), VERSION), "last_check": s.get("last_check"),
                "check_error": s.get("check_error"), "running": self.running, "phase": self.phase, "error": self.error,
                "pending": bool(s.get("pending")), "failed": s["failed"],
                "history": list(reversed(s["history"][-10:])), "folder": HERE}

    def check(self):
        s = self.state()
        if not SERVER_UPDATE_REPO:
            return s
        try:
            s["latest"] = server_update.latest_on_github(SERVER_UPDATE_REPO, GITHUB_API_URL)
            s["check_error"] = None
        except Exception as e:  # noqa: BLE001
            s["check_error"] = str(e)[:300]
        s["last_check"] = int(time.time())
        self._save(s)
        return s

    def start(self, zip_bytes=None, source=None):
        """Update from GitHub (zip_bytes None) or from an uploaded .zip, in the background."""
        if self.running or self.state().get("pending"):
            return False, "An update is already running."
        if zip_bytes is None and not SERVER_UPDATE_REPO:
            return False, "No GitHub repository is set (setting server_update_repo). You can update from a .zip instead."
        self.running, self.phase, self.error = True, "starting", None
        threading.Thread(target=self._run, args=(zip_bytes, source), daemon=True, name="server-update").start()
        return True, "Update started."

    def _run(self, zip_bytes, source):
        tmp = tempfile.mkdtemp(prefix="llmsrv-update-")
        try:
            if zip_bytes is None:
                self.phase = "looking for the newest version"
                latest = self.check().get("latest") or {}
                if not server_update.is_newer(latest.get("version"), VERSION):
                    self.phase = None
                    self.error = f"Already up to date ({VERSION})."
                    return
                self.phase = f"downloading {latest['version']}"
                zip_bytes = server_update._get(latest["zip_url"], timeout=120, accept="application/zip")
                source = f"GitHub {SERVER_UPDATE_REPO} ({latest.get('source')})"
            self.phase = "checking the new files"
            new = server_update.unpack(zip_bytes, tmp)
            version = server_update.check_package(new)
            self.phase = "waiting for running requests to finish"
            t0 = time.time()
            while manager.status()["in_flight"] > 0 or gate.waiting > 0:
                if time.time() - t0 > 1800:
                    raise RuntimeError("the server stayed busy for 30 minutes; try again later")
                time.sleep(3)
            self.phase = "backing up and copying the new files"
            backup = server_update.backup(HERE, self.backups, VERSION)
            added = server_update.apply(new, HERE)
            pid = str(os.getpid())
            pending = {"id": f"{int(time.time())}-{pid}", "versions": [VERSION, version], "backup": backup,
                       "added": added, "source": source, "started": int(time.time())}
            s = self.state()
            s["pending"] = pending
            self._save(s)
            # The guard runs from the backup (known-good code) and restores it if the new version never gets healthy.
            subprocess.Popen([sys.executable, os.path.join(backup, "server_update.py"), "--guard", "--state", self.path,
                              "--id", pending["id"], "--folder", HERE, "--backup", backup, "--label", LAUNCHD_LABEL,
                              "--pid", pid, "--timeout", str(RUNTIME_VERIFY_SECONDS + min(300, RUNTIME_VERIFY_SECONDS))],
                             start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, cwd="/")
            manager._event(f"server update: {VERSION} → {version} ({source}); restarting", kind="load")
            self.phase = "restarting"
            _restart_self()
        except Exception as e:  # noqa: BLE001
            self.error = str(e)[:400]
            manager._event(f"server update failed before anything changed: {self.error}", kind="error")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            self.running = False
            if self.phase != "restarting":
                self.phase = None

    def resume(self):
        if self.state().get("pending"):
            self.running, self.phase = True, "checking the new version"
            threading.Thread(target=self._verify, daemon=True, name="server-verify").start()

    def _verify(self):
        s = self.state()
        p = s["pending"]
        deadline = time.time() + RUNTIME_VERIFY_SECONDS
        ok, why = None, "the model did not become ready in time"
        while time.time() < deadline:
            ok, w = _runtime_healthy()
            why = w or why
            if ok or (ok is False and why.startswith("fatal:")):
                break
            time.sleep(5)
        s = self.state()
        if not s.get("pending") or s["pending"].get("id") != p["id"]:
            self.running, self.phase = False, None
            return  # the guard already handled it
        s["pending"] = None
        if ok:
            s["history"].append({"time": int(time.time()), "result": "ok", "versions": p["versions"],
                                 "note": p.get("source") or ""})
            self._save(s)
            server_update.prune_backups(self.backups)
            manager._event(f"server updated: {p['versions'][0]} → {p['versions'][1]}", kind="ready")
            self.running, self.phase = False, None
            return
        server_update.restore(p["backup"], HERE, p.get("added") or [])
        s["history"].append({"time": int(time.time()), "result": "rolled back", "versions": p["versions"], "note": why})
        if p["versions"][1] not in s["failed"]:
            s["failed"].append(p["versions"][1])
        self._save(s)
        manager._event(f"server update rolled back ({why}): back to {p['versions'][0]}", kind="error")
        self.phase = "rolling back"
        _restart_self()


server_updater = ServerUpdater()


def _child_pid():
    proc = manager.proc
    return proc.pid if proc is not None and proc.poll() is None else None


perf = performance.Performance(
    os.path.join(DATA_DIR, "performance.json"), PERFORMANCE_MODE, POWER_SAVE_DUTY_PCT, THROTTLE_DUTY_PCT,
    AUTO_IDLE_SECONDS, hooks={"child_pid": _child_pid, "busy": lambda: manager.in_flight > 0,
                              "event": lambda text: manager._event(text, kind="info")},
    throttle_hold_seconds=THROTTLE_HOLD_SECONDS, balanced_duty_pct=BALANCED_DUTY_PCT)


def _set_runtime_mode(mode):
    global RUNTIME_UPDATES
    settings_registry.write_config(CONFIG_PATH, {"runtime_updates": mode})
    _CONFIG["runtime_updates"] = mode  # applies now: no restart needed
    RUNTIME_UPDATES = mode


updater = runtime_update.Updater(
    os.path.join(DATA_DIR, "runtime_update.json"), os.path.join(DATA_DIR, "runtimes"), UV_BIN, PYPI_URL,
    hooks={
        "current_bins": lambda: {"mlx-lm": MLX_SERVER_BIN, "mlx-vlm": VISION_SERVER_BIN},
        "config_values": lambda: {k: _CONFIG.get(k) for k in _BIN_KEYS},
        "env_locked": lambda: [k for k in _BIN_KEYS if os.environ.get("LLM_SERVER_" + k.upper())],
        "write_config": lambda changes: settings_registry.write_config(CONFIG_PATH, changes),
        "restart": lambda: _restart_self(),
        "event": lambda text, kind: manager._event(text, kind=kind),
        "busy": lambda: manager.status()["in_flight"] > 0 or gate.waiting > 0,
        "healthy": _runtime_healthy,
        "mode": lambda: RUNTIME_UPDATES,
    }, verify_timeout=RUNTIME_VERIFY_SECONDS)


def _runtime_daily():
    try:
        updater.daily()
    except Exception as e:  # noqa: BLE001
        manager._log(f"runtime update check error: {e}")
    if SERVER_UPDATE_REPO and RUNTIME_UPDATES != "off":
        try:
            s = server_updater.check()
            v = (s.get("latest") or {}).get("version")
            if server_update.is_newer(v, VERSION) and s.get("notified") != v:
                s["notified"] = v
                server_updater._save(s)
                manager._event(f"server update available: {VERSION} → {v} (Dashboard → Server version → Update now)",
                               kind="info")
        except Exception as e:  # noqa: BLE001
            manager._log(f"server update check error: {e}")


def daily_scheduler():
    last_triggered = None
    last_runtime = None
    if RUNTIME_UPDATES != "off" and time.time() - (updater.state.get("last_check") or 0) > 86400:
        # first start, or the Mac was off at check time: look once (no install outside the daily window)
        threading.Timer(60, lambda: updater.check() if not updater.running else None).start()
    while True:
        now = datetime.datetime.now()
        if now.hour == RUNTIME_UPDATE_HOUR and last_runtime != now.date():
            last_runtime = now.date()
            threading.Thread(target=_runtime_daily, daemon=True, name="runtime-daily").start()
        due = now.replace(hour=DAILY_RESTART_HOUR, minute=DAILY_RESTART_MINUTE, second=0, microsecond=0)
        # A 5-minute window, not the exact minute: a busy machine or a Mac waking from sleep still gets its reload.
        if due <= now < due + datetime.timedelta(minutes=5):
            if last_triggered != now.date():
                try:
                    manager.daily_check()
                except Exception as e:
                    manager._log(f"daily_check error: {e}")
                last_triggered = now.date()
        time.sleep(20)


class ProxyHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    # ------------------------------------------------------------ access
    def _is_local(self):
        return bool(self.client_address) and self.client_address[0] in ("127.0.0.1", "::1")

    def _presented_key(self):
        auth = self.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return (self.headers.get("X-API-Key") or "").strip()

    def _drain_body(self):
        """Read (and drop) a request body we answer without using: closing a socket with unread bytes makes macOS
        send a reset, and the client would see "connection reset" instead of our 401/429 and its Retry-After."""
        try:
            left = int(self.headers.get("Content-Length") or 0)
            while left > 0:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                left -= len(chunk)
        except (OSError, ValueError):
            pass

    def _authorized(self):
        """With api_keys set, /v1/* and every admin change need a known key (the dashboard and chat pages send
        the one saved in the browser). Records the key's label as the caller. Without keys: always allowed."""
        self._key_label = None
        if not API_KEYS:
            return True
        key = self._presented_key()
        if key in API_KEYS:
            self._key_label = API_KEYS[key]
            if not limiter.allow(self._key_label, KEY_LIMITS.get(self._key_label)):
                self._drain_body()
                self._json(429, {"error": {"message": f"Rate limit for '{self._key_label}' reached "
                                           f"({KEY_LIMITS.get(self._key_label)} requests per minute).",
                                           "type": "rate_limit_error", "code": "rate_limited"}},
                           {"Retry-After": "20"})
                return False
            return True
        self._drain_body()
        self._json(401, {"error": {"message": "This server needs an API key: send 'Authorization: Bearer <key>'. "
                                              "Ask its owner for one.",
                                   "type": "authentication_error", "code": "invalid_api_key"}},
                   {"WWW-Authenticate": "Bearer"})
        return False

    _TAG_CHARS = re.compile(r"[^A-Za-z0-9._@:+-]+")

    def _caller_label(self):
        """Who sent the request, for the dashboard: the API key's label, else the caller's IP. A router such as
        LocalLLMProxy sends the real client's tag in X-Client; it is shown first: "jira-bot via 192.168.1.9".
        Only a label for statistics: access and limits still go by the API key, so a made-up tag can't gain anything
        (and "via ..." always shows where it really came from)."""
        base = getattr(self, "_key_label", None) or (self.client_address[0] if self.client_address else None)
        tag = (self.headers.get("X-Client") or self.headers.get("X-Client-Tag") or "").strip()
        tag = self._TAG_CHARS.sub("-", tag).strip("-")[:48]
        if not tag or tag == base:
            return base
        return f"{tag} via {base}" if base else tag

    def _needs_key(self, method):
        route = urlparse(self.path).path
        if route.startswith("/v1/") or route in ("/models", "/completions", "/chat/completions"):
            return True
        return method != "GET" and route.startswith("/admin/")

    def _json(self, status, obj, extra_headers=None):
        body = json.dumps(obj).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self._cors_headers()
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionError, OSError):
            pass  # client went away; nothing to do

    def _error(self, status, message, etype, code=None, retry_after=None):
        if getattr(self, "_headers_sent", False):
            # A stream is already open (a retry after the model refused the prompt): end it with the error.
            try:
                err = json.dumps({"error": {"message": message, "type": etype, "code": code}})
                self.wfile.write(f"data: {err}\n\ndata: [DONE]\n\n".encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionError, OSError):
                pass
            return
        self._json(status, {"error": {"message": message, "type": etype, "code": code}},
                   {"Retry-After": str(retry_after)} if retry_after else None)

    def _models_list(self):
        data = []
        seen = set()
        loaded = manager.status()["current_model"]
        default = catalog.default()
        vision = {m["id"]: m["vision"] for m in catalog.list()}
        def entry(mid, target):
            e = {"id": mid, "object": "model", "owned_by": "local"}
            # Thinking levels (and vision) in the field names clients look for, so apps can offer a level picker
            e.update(reasoning.model_fields(manager.thinking_info(target), vision.get(resolve_model(target))))
            ctx = manager.context_length(target)
            if ctx:
                # Field names used by vLLM, llama.cpp, LM Studio and OpenRouter-style clients to size their
                # own context management (when to compact / summarize).
                e.update(context_length=ctx, max_context_length=ctx, max_model_len=ctx)
            return e

        for m in [loaded, default] + [e["id"] for e in catalog.list() if e["downloaded"]]:
            if m and m not in seen and catalog.is_enabled(m):
                data.append(entry(m, m))
                seen.add(m)
        for alias in MODEL_ALIASES:
            if alias not in seen and catalog.is_enabled(MODEL_ALIASES[alias]):
                data.append(entry(alias, MODEL_ALIASES[alias]))
                seen.add(alias)
        for c in companions.items:
            if c not in seen:
                data.append({"id": c, "object": "model", "owned_by": "local-companion"})
                seen.add(c)
        for m in remotes.list():
            if m["name"] not in seen:
                data.append({"id": m["name"], "object": "model", "owned_by": "remote"})
                seen.add(m["name"])
        for p in PRESETS.list():
            if p["id"] not in seen:
                target = resolve_model(p["model"]) if p["model"] else catalog.default()
                e = dict(entry(p["id"], target), owned_by="preset", preset_of=target)
                if p["description"]:
                    e["description"] = p["description"]
                data.append(e)
                seen.add(p["id"])
        return {"object": "list", "data": data}

    def do_GET(self):
        if self._needs_key("GET") and not self._authorized():
            return
        route = urlparse(self.path).path
        if route == "/":
            self.send_response(302)
            self.send_header("Location", "/chat")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if route in ("/dashboard", "/chat"):
            body = page_html("chat.html" if route == "/chat" else "dashboard.html")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._cors_headers()
            self.end_headers()
            self.wfile.write(body)
            return
        if route == "/api/stats":
            rng = (parse_qs(urlparse(self.path).query).get("range") or ["24h"])[0]
            self._json(200, store.stats(rng, gpu_limit_bytes=manager.gpu_limit_bytes(), sample_interval=SAMPLE_INTERVAL))
            return
        if self.path == "/admin/status":
            self._json(200, dict(manager.status(), companions=companions.status()))
            return
        if self.path == "/admin/health":
            s = manager.status()
            self._json(200 if s["state"] == "ready" else 503, s)
            return
        if self.path == "/admin/remotes":
            self._json(200, {
                "remotes": remotes.list(),
                "default_model": catalog.default(),
                "aliases": MODEL_ALIASES,
            })
            return
        if self.path in ("/v1/models", "/models"):
            self._json(200, self._models_list())
            return
        if route.startswith(("/v1/models/", "/models/")):
            # One model (OpenAI's GET /v1/models/{id}); ids may contain "/" (mlx-community/...).
            mid = unquote(route.split("/models/", 1)[1])
            found = next((e for e in self._models_list()["data"] if e["id"] == mid), None)
            if found:
                self._json(200, found)
            else:
                self._error(404, f"The model '{mid}' does not exist", "invalid_request_error", code="model_not_found")
            return
        if self.path == "/admin/settings":
            self._json(200, settings_view(editable=self._is_local()))
            return
        if self.path == "/admin/uninstall":
            self._json(200, {"items": _uninstall_plan(), "editable": self._is_local()})
            return
        if self.path == "/admin/runtime":
            self._json(200, dict(updater.status(), editable=self._is_local(), update_hour=RUNTIME_UPDATE_HOUR))
            return
        if self.path == "/admin/performance":
            self._json(200, dict(perf.status(), editable=self._is_local() or not API_KEYS))
            return
        if self.path == "/admin/server":
            self._json(200, dict(server_updater.status(), editable=self._is_local()))
            return
        if self.path == "/admin/connect":
            self._json(200, connect_info())
            return
        if route == "/admin/hf/search":
            self._hf_search()
            return
        if self.path == "/admin/recommended":
            self._json(200, recommended_models())
            return
        if self.path == "/admin/info":
            # Everything LocalLLMProxy needs to route here: who we are, what we can serve, how busy we are.
            st = manager.status()
            self._json(200, {
                "server": "LocalLLMServer", "version": VERSION, "name": MACHINE_NAME,
                "state": st["state"], "loaded": st["current_model"], "backend": st["backend"],
                "default": catalog.default(), "in_flight": st["in_flight"], "queued": st["queued"],
                "gpu_limit_gib": st["gpu_limit_gib"], "max_context_tokens": st["max_context_tokens"],
                "vision_available": st["vision_available"], "idle_switch_seconds": IDLE_SWITCH_SECONDS,
                "single_stream": bool(st["current_model"] and manager.drafter(st["current_model"])),
                "serving_mode": st["serving_mode"], "serving_mode_pending": st["serving_mode_pending"],
                "serving_modes": st["serving_modes"],
                # e.g. "throttle" or "power_save": a router may prefer another machine while this Mac is held back
                "performance": perf.status()["effective"],
                "models": [{"id": m["id"], "vision": m["vision"], "size_bytes": m["size_bytes"],
                            "default": m["default"], "aliases": m["aliases"],
                            "resident": m["id"] in companions.items,
                            "reasoning_efforts": manager.reasoning_efforts(m["id"]),
                            **{k: v for k, v in reasoning.model_fields(manager.thinking_info(m["id"])).items()
                               if k in ("reasoning", "supported_parameters")}}
                           for m in catalog.list() if m["downloaded"] and m["enabled"]
                           and m["id"] not in companions.items]
                          + [{"id": c, "vision": False, "size_bytes": None, "default": False, "aliases": [],
                              "resident": True} for c in companions.items],
                "resident": companions.ready_ids(), "companions": companions.status(),
            })
            return
        if self.path == "/admin/models":
            st = manager.status()
            gpu = manager.gpu_limit_bytes()
            self._json(200, {"models": [dict(m, loaded=(m["id"] == st["current_model"]),
                                             fits=(not gpu or not m["size_bytes"] or m["size_bytes"] < gpu * FIT_SHARE))
                                        for m in catalog.list()],
                             "default": catalog.default(), "loaded": st["current_model"],
                             "gpu_limit_gib": st["gpu_limit_gib"], "disk_free_gib": _disk_free_gib()})
            return
        self._forward("GET")

    def _hf_search(self):
        """GET /admin/hf/search?q=&author=&sort=downloads|likes|recent|trending&kind=any|text|vision&min_gb=&max_gb=
        MLX models on Hugging Face, with size, whether each fits this Mac and whether it is already here."""
        qs = parse_qs(urlparse(self.path).query)
        arg = lambda k, d="": (qs.get(k) or [d])[0]  # noqa: E731

        def num(k):
            try:
                v = float(arg(k))
                return v if v >= 0 else None
            except ValueError:
                return None
        results, note = model_catalog.search_hub(arg("q"), arg("author"), arg("sort", "downloads"), arg("kind", "any"),
                                                 num("min_gb"), num("max_gb"))
        gpu = manager.gpu_limit_bytes() or manager._hardware()["gpu_limit"]
        busy = set(catalog.downloading())
        for r in results:
            size = r["size_bytes"]
            r["fit"] = (None if not size or not gpu else "fits" if size < gpu * 0.6
                        else "tight" if size < gpu * FIT_SHARE else "too_big")
            r["downloaded"] = model_catalog.local_model_info(r["id"])["downloaded"]
            r["downloading"] = r["id"] in busy
        self._json(200, {"results": results, "note": note, "gpu_limit_gib": round((gpu or 0) / 1024 ** 3, 1),
                         "disk_free_gib": _disk_free_gib()})

    def _settings_admin(self):
        """POST /admin/settings {"changes": {key: value|null}} writes config.json; POST /admin/restart_server
        restarts this server so they apply. Both only from this Mac: the server may be open to the network."""
        if not self._is_local():
            self._json(403, {"ok": False, "error": "Settings can only be changed from this Mac itself."})
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) if length else b"{}")
        except ValueError:
            self._json(400, {"ok": False, "error": "invalid JSON"})
            return
        if self.path == "/admin/restart_server":
            port = _port_after_restart()
            self._json(200, {"ok": True, "port": port, "message": "restarting; the page reconnects in a few seconds"
                             + ("" if port == LISTEN_PORT else f" on port {port}")})
            threading.Thread(target=_restart_self, daemon=True).start()
            return
        changes = body.get("changes") if isinstance(body, dict) else None
        if not isinstance(changes, dict) or not changes:
            self._json(400, {"ok": False, "error": 'send {"changes": {"<setting>": <value or null>}}'})
            return
        bad = [k for k in changes if k in _SECRET]
        if bad:
            self._json(400, {"ok": False, "error": "API keys are edited in config.json only (they are never shown here)."})
            return
        try:
            _check_ports(changes)
            settings_registry.write_config(CONFIG_PATH, changes)
        except (ValueError, OSError) as e:
            self._json(400, {"ok": False, "error": str(e)})
            return
        manager._event("settings changed: " + ", ".join(sorted(changes)) + " (restart to apply)", kind="info")
        self._json(200, dict(settings_view(editable=True), ok=True))

    def _uninstall(self):
        """POST /admin/uninstall {"items": ["data", "logs", "models", "tools", "folder"], "confirm": "UNINSTALL"}.
        Only from this Mac. Stops the models, then hands over to uninstall.py, which stops this server too."""
        if not self._is_local():
            self._json(403, {"ok": False, "error": "Uninstalling is only allowed from this Mac itself."})
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) if length else b"{}") or {}
        except ValueError:
            self._json(400, {"ok": False, "error": "invalid JSON"})
            return
        if body.get("confirm") != "UNINSTALL":
            self._json(400, {"ok": False, "error": 'Type UNINSTALL to confirm.'})
            return
        items = [i for i in (body.get("items") or []) if i in ("data", "logs", "models", "tools", "folder")]
        self._json(200, {"ok": True, "items": ["service"] + items,
                         "message": "Uninstalling. The server stops in a few seconds; this page will stop working."})
        threading.Thread(target=_run_uninstall, args=(items,), daemon=True).start()

    def _performance_admin(self):
        """POST /admin/performance {"mode": "max|balanced|power_save|auto"} or {"throttle_minutes": N} (0 = stop)."""
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) if length else b"{}") or {}
            if "mode" in body:
                perf.set_mode(body["mode"])
            if "throttle_minutes" in body:
                minutes = float(body["throttle_minutes"])
                if not 0 <= minutes <= 24 * 60:
                    raise ValueError("throttle_minutes must be between 0 and 1440")
                perf.throttle(minutes)
        except (ValueError, TypeError) as e:
            self._json(400, {"ok": False, "error": str(e)})
            return
        self._json(200, dict(perf.status(), ok=True, editable=True))

    def _server_admin(self, action):
        """POST /admin/server/{check|update|upload}: update this server. upload: the body is a project .zip."""
        if not self._is_local():
            self._json(403, {"ok": False, "error": "The server can only be updated from this Mac itself."})
            return
        length = int(self.headers.get("Content-Length", 0))
        if length > 100 * 1024 * 1024:
            self._json(413, {"ok": False, "error": "That file is too big to be a LocalLLMServer .zip."})
            return
        data = self.rfile.read(length) if length else b""
        if action == "check":
            server_updater.check()
        elif action in ("update", "upload"):
            if action == "upload" and not data.startswith(b"PK"):
                self._json(400, {"ok": False, "error": "Choose a .zip file of LocalLLMServer."})
                return
            ok, msg = server_updater.start(data if action == "upload" else None,
                                           source="uploaded .zip" if action == "upload" else None)
            if not ok:
                self._json(409, {"ok": False, "error": msg})
                return
        else:
            self._json(404, {"ok": False, "error": f"unknown action '{action}'"})
            return
        self._json(200, dict(server_updater.status(), ok=True, editable=True))

    def _runtime_admin(self, action):
        """POST /admin/runtime/{check|update|mode}: runtime updates. Only from this Mac (like settings)."""
        if not self._is_local():
            self._json(403, {"ok": False, "error": "Runtime updates can only be managed from this Mac itself."})
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) if length else b"{}") or {}
        except ValueError:
            self._json(400, {"ok": False, "error": "invalid JSON"})
            return
        if action == "check":
            updater.check()
        elif action == "update":
            ok, msg = updater.start_update(auto=False)
            if not ok:
                self._json(409, {"ok": False, "error": msg})
                return
            manager._event("runtime update started from the dashboard", kind="load")
        elif action == "mode":
            mode = body.get("mode")
            if mode not in ("off", "notify", "auto"):
                self._json(400, {"ok": False, "error": 'mode must be "off", "notify" or "auto"'})
                return
            if os.environ.get("LLM_SERVER_RUNTIME_UPDATES"):
                self._json(409, {"ok": False, "error": "Set by the environment variable LLM_SERVER_RUNTIME_UPDATES."})
                return
            _set_runtime_mode(mode)
            manager._event(f"runtime updates: {mode}", kind="info")
        else:
            self._json(404, {"ok": False, "error": f"unknown action '{action}'"})
            return
        self._json(200, dict(updater.status(), ok=True, editable=True, update_hour=RUNTIME_UPDATE_HOUR))

    def _model_admin(self, action):
        """POST /admin/models/{download|default|enable|disable|delete} with {"model": "<repo id>"}."""
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) if length else b"{}")
            model = resolve_model((body.get("model") or "").strip() or None) if action != "download" else (body.get("model") or "").strip()
        except (ValueError, AttributeError):
            self._json(400, {"ok": False, "error": "invalid JSON"})
            return
        try:
            if action == "download":
                if model_catalog.local_model_info(model)["downloaded"] and model not in catalog.downloading():
                    raise ValueError(f"'{model}' is already downloaded.")
                if not model_catalog.REPO_RE.match(model):
                    raise ValueError("Use the Hugging Face name, like 'mlx-community/Qwen3.8-27B-8bit'.")
                total = model_catalog.remote_repo_size(model)
                gpu = manager.gpu_limit_bytes() or manager._hardware()["gpu_limit"]
                if total and gpu and total > gpu * FIT_SHARE:
                    raise ValueError(f"'{model}' is {total / 1024 ** 3:.1f} GB, too big for this Mac's "
                                     f"{gpu / 1024 ** 3:.0f} GB of GPU memory (it needs room for context too).")
                free = _disk_free_gib()
                if total and free is not None and total > (free - 20) * 1024 ** 3:  # keep 20 GB spare
                    raise ValueError(f"Not enough free disk space for '{model}' ({total / 1024 ** 3:.1f} GB).")
                catalog.start_download(model, total, on_done=lambda r, ok, err: manager._event(
                    f"download {'finished' if ok else 'failed'}: {r}" + ("" if ok else f" ({err})"),
                    kind="load" if ok else "error"))
                manager._event(f"downloading {model}" + (f" ({total / 1024 ** 3:.1f} GB)" if total else ""), kind="load")
            elif action == "default":
                catalog.set_default(model)
                manager._event(f"default model set to {model}", kind="load")
            elif action in ("enable", "disable"):
                if action == "disable" and model == catalog.default():
                    raise ValueError(f"'{model}' is the default model; choose another default before disabling it.")
                if action == "disable" and manager.status()["current_model"] == model:
                    raise ValueError(f"'{model}' is loaded right now; load another model first.")
                catalog.set_enabled(model, action == "enable")
                manager._event(f"{action}d model {model}", kind="load")
            elif action == "delete":
                if not self._is_local():
                    self._json(403, {"ok": False, "error": "Deleting model files is only allowed from this Mac itself."})
                    return
                if manager.status()["current_model"] == model or manager.desired_model == model:
                    raise ValueError(f"'{model}' is loaded right now; load another model first.")
                freed = catalog.delete(model)
                manager._event(f"deleted model files of {model} ({freed / 1024 ** 3:.1f} GB freed)", kind="stop")
            else:
                self._json(404, {"ok": False, "error": f"unknown action '{action}'"})
                return
        except ValueError as e:
            self._json(400, {"ok": False, "error": str(e)})
            return
        self._json(200, {"ok": True, "model": model})

    def do_POST(self):
        if self._needs_key("POST") and not self._authorized():
            return
        if self.path in ("/admin/settings", "/admin/restart_server"):
            self._settings_admin()
            return
        if self.path == "/admin/uninstall":
            self._uninstall()
            return
        if self.path.startswith("/admin/runtime/"):
            self._runtime_admin(self.path[len("/admin/runtime/"):])
            return
        if self.path == "/admin/performance":
            self._performance_admin()
            return
        if self.path.startswith("/admin/server/"):
            self._server_admin(self.path[len("/admin/server/"):])
            return
        if self.path == "/admin/stop":
            manager.manual_stop()
            self._json(200, manager.status())
            return
        if self.path == "/admin/serving_mode":
            length = int(self.headers.get("Content-Length", 0))
            try:
                mode = json.loads(self.rfile.read(length) if length else b"{}").get("mode")
            except (json.JSONDecodeError, AttributeError):
                mode = None
            if mode not in ("single", "parallel"):
                self._json(400, {"ok": False, "error": 'mode must be "single" or "parallel"'})
                return
            if not manager.status()["serving_modes"]:
                self._json(409, {"ok": False, "error": "the loaded model has no drafter: it always runs in parallel"})
                return
            changed = manager.request_mode(mode)
            self._json(200, {"ok": True, "changed": changed, **manager.status()})
            return
        if self.path == "/admin/restart":
            started = manager.restart("manual restart", crash=False)
            self._json(200, {"ok": started, **manager.status()})
            return
        if self.path == "/admin/load":
            length = int(self.headers.get("Content-Length", 0))
            payload = self.rfile.read(length) if length else b"{}"
            try:
                model = resolve_model(json.loads(payload).get("model"))
            except (json.JSONDecodeError, AttributeError):
                model = catalog.default()
            if not catalog.is_enabled(model):
                self._json(409, {"ok": False, "error": f"'{model}' is disabled; enable it first.", **manager.status()})
                return
            if REQUIRE_DOWNLOADED and not manager.is_downloaded(model):
                self._json(409, {"ok": False, "error": f"'{model}' is not (fully) downloaded; download it first.", **manager.status()})
                return
            ok, err, _ = manager.ensure_model(model, wait=LOAD_TIMEOUT, force=True)
            self._json(200 if ok else 409, {"ok": ok, "error": err, **manager.status()})
            return
        if self.path.startswith("/admin/models/"):
            self._model_admin(self.path[len("/admin/models/"):])
            return
        if self.path == "/admin/remotes":
            length = int(self.headers.get("Content-Length", 0))
            payload = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(payload)
            except json.JSONDecodeError:
                self._json(400, {"error": "invalid JSON"})
                return
            name = (body.get("name") or "").strip()
            host = (body.get("host") or "").strip()
            port = body.get("port")
            model = (body.get("model") or "").strip() or None
            if not name or not host or not port:
                self._json(400, {"error": "name, host and port are required"})
                return
            try:
                port = int(port)
            except (TypeError, ValueError):
                self._json(400, {"error": "port must be a number"})
                return
            remotes.add(name, host, port, model)
            self._json(200, {"ok": True, "remotes": remotes.list()})
            return
        self._forward("POST")

    def do_PUT(self):
        if self._needs_key("PUT") and not self._authorized():
            return
        self._forward("PUT")

    def do_DELETE(self):
        if self._needs_key("DELETE") and not self._authorized():
            return
        if self.path.startswith("/admin/remotes"):
            qs = parse_qs(urlparse(self.path).query)
            name = (qs.get("name") or [""])[0]
            existed = remotes.remove(name) if name else False
            self._json(200 if existed else 404, {"ok": existed})
            return
        self._forward("DELETE")

    # ------------------------------------------------------------ forwarding
    def _watch_client(self, stop, epoch):
        """While a local request is waiting on the model, notice if the client hangs up. After a short
        grace period (clients sometimes reconnect), cancel the now pointless generation."""
        gone_at = None
        while not stop.wait(1.0):
            if gone_at is None:
                if client_gone(self.connection):
                    gone_at = time.time()
                    self._client_left = True
            elif time.time() - gone_at >= ABANDON_GRACE:
                # Cancelling means reloading the model, which would also kill everyone else's request: wait until
                # this abandoned one is the only thing running.
                if manager.status()["in_flight"] > 1:
                    if not getattr(self, "_cancel_deferred", False):
                        self._cancel_deferred = True
                        manager._log("client left, but other requests are running: cancelling its generation later")
                    continue
                manager.cancel_generation(epoch, "client disconnected before the reply was ready; cancelling its generation")
                return

    def _proxy_once(self, upstream, method, payload, track=None, epoch=None):
        stop = threading.Event()
        if epoch is not None:
            threading.Thread(target=self._watch_client, args=(stop, epoch), daemon=True).start()
        try:
            return self._proxy_once_inner(upstream, method, payload, track)
        finally:
            stop.set()

    def _proxy_once_inner(self, upstream, method, payload, track=None):
        """One attempt to forward the request, streaming the reply to the client as it arrives.

        Returns a tuple:
          ("done", body_bytes, status)        reply fully delivered
          ("client_gone",)                    the CLIENT hung up (never a reason to restart the model)
          ("error_before", exc)               upstream failed before anything was sent to the client
          ("http_error", status, headers, body)  upstream answered with an HTTP error (nothing sent yet)
          ("error_mid", exc, is_sse)          upstream died after we started replying"""
        req = urllib.request.Request(upstream + self.path, data=payload, method=method)
        t_send = time.time()
        t_first = None
        for k, v in self.headers.items():
            if k.lower() not in ("host", "content-length"):
                req.add_header(k, v)
        try:
            resp = urllib.request.urlopen(req, timeout=STALL_SECONDS)
        except urllib.error.HTTPError as e:
            try:
                body = e.read()
            finally:
                e.close()
            refusal = _memory_refusal(body)
            if refusal:
                return ("refused", refusal)
            return ("http_error", e.code, list(e.headers.items()) if e.headers else [], body)
        except (urllib.error.URLError, socket.timeout, OSError, http.client.HTTPException) as e:
            return ("error_before", e)

        with resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            is_sse = "event-stream" in ctype
            if not getattr(self, "_headers_sent", False):  # a retry continues the stream already open
                try:
                    self.send_response(resp.status)
                    for k, v in resp.getheaders():
                        if k.lower() not in ("content-length", "transfer-encoding", "connection"):
                            self.send_header(k, v)
                    for k, v in (getattr(self, "_extra_headers", None) or {}).items():
                        self.send_header(k, v)
                    self._cors_headers()
                    self.end_headers()
                    self._headers_sent = True
                except (BrokenPipeError, ConnectionError, OSError):
                    return ("client_gone",)
            buf = bytearray()
            tail = b""
            chunks = 0
            while True:
                try:
                    # read1 returns as soon as ANY data is available, so streamed replies reach the
                    # client incrementally (read(n) would wait for n bytes or EOF).
                    chunk = resp.read1(65536)
                except (socket.timeout, OSError, http.client.HTTPException) as e:
                    return ("error_mid", e, is_sse)
                if not chunk:
                    break
                if is_sse and t_first is None and b'"error"' in chunk:
                    refusal = _memory_refusal(chunk)
                    if refusal:
                        # The model server refused the prompt before writing anything: keep this from the
                        # client so the request can be shortened and retried on the same open stream.
                        try:
                            while resp.read1(65536):
                                pass
                        except (socket.timeout, OSError, http.client.HTTPException):
                            pass
                        return ("refused", refusal)
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionError, OSError):
                    return ("client_gone",)  # client left mid-reply: stop reading, leave the model alone
                if is_sse:
                    if t_first is None and _TOKEN_RE.search(chunk):
                        t_first = time.time()  # first generated token: everything before it was prompt reading
                    tail = (tail + chunk)[-4096:]
                    chunks += chunk.count(b"data:") - chunk.count(b"data: [DONE]")  # events that carry text
                elif len(buf) < 16 * 1024 * 1024:
                    buf.extend(chunk)
                if track:
                    track()
            if is_sse and resp.status == 200 and b"[DONE]" not in tail:
                return ("error_mid", RuntimeError("stream ended without [DONE]"), True)
            return ("done", bytes(buf), resp.status, {"sse": is_sse, "tail": tail, "chunks": chunks,
                                                      "t_send": t_send, "t_first": t_first, "t_end": time.time()})

    def _end_broken_stream(self, message):
        """Finish a streamed reply that was cut off with a proper error + [DONE] instead of a
        silent truncation, so clients report the real reason."""
        try:
            err = json.dumps({"error": {"message": message, "type": "upstream_interrupted"}})
            self.wfile.write(f"data: {err}\n\ndata: [DONE]\n\n".encode())
            self.wfile.flush()
        except (BrokenPipeError, ConnectionError, OSError):
            pass

    def _note_done(self, outcome):
        """A reply was delivered: record real token counts when the model reported them, else estimates."""
        rec = self._rec
        if rec is None:
            return
        rec["status"] = "ok"
        body, info = outcome[1], (outcome[3] if len(outcome) > 3 else {})
        rec["stream"] = bool(info.get("sse"))
        prompt = completion = None
        if info.get("sse"):
            tail = info.get("tail", b"").decode("utf-8", "replace")
            p = re.findall(r'"prompt_tokens"\s*:\s*(\d+)', tail)
            c = re.findall(r'"completion_tokens"\s*:\s*(\d+)', tail)
            k = re.findall(r'"cached_tokens"\s*:\s*(\d+)', tail)
            if k:
                rec["cached"] = int(k[-1])
            if info.get("t_first"):
                # Streams show where the time went: reading the prompt (until the first token) vs writing.
                rec["ttft_ms"] = int((info["t_first"] - info["t_send"]) * 1000)
                rec["gen_ms"] = int((info["t_end"] - info["t_first"]) * 1000)
            if p and c:
                prompt, completion = int(p[-1]), int(c[-1])
            if re.search(r'"finish_reason"\s*:\s*"length"', tail):
                manager._log(f"reply reached max_tokens and was cut off ({c[-1] if c else '?'} tokens written)")
            else:
                completion = info.get("chunks", 0)  # roughly one token per streamed event
                rec["estimated"] = True
        else:
            try:
                usage = json.loads(body).get("usage") or {}
                prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                if cached is not None:
                    rec["cached"] = int(cached)
            except (ValueError, AttributeError, TypeError):
                pass
            if completion is None:
                rec["estimated"] = True
        if prompt is not None:
            if rec.get("prompt_raw_est") and rec.get("model"):
                manager.astate.observe_tokens(resolve_model(rec["model"]), rec["prompt_raw_est"], prompt)
            rec["prompt"] = prompt
        if completion is not None:
            rec["completion"] = completion

    def _record(self):
        rec = getattr(self, "_rec", None)
        if rec:
            store.log_request(rec["model"], rec["prompt"], rec["completion"], self._latency_ms(), rec["queue_ms"],
                              rec["status"], max(rec["attempts"], 1), rec["stream"], rec["estimated"],
                              ttft_ms=rec.get("ttft_ms"), gen_ms=rec.get("gen_ms"), cached_tokens=rec.get("cached"),
                              images=rec.get("images", 0), backend=rec.get("backend"), client=rec.get("client"),
                              thinking=rec.get("thinking"))

    def _latency_ms(self):
        return int((time.time() - self._t0) * 1000)

    def _forward(self, method):
        self._t0 = time.time()
        self._client_left = False
        self._headers_sent = False   # True once a reply (stream) has been started to the client
        self._extra_headers = {}     # X-Context-* headers added to the reply
        self._rec = None  # set for completion requests; written to the usage DB however the request ends
        try:
            self._forward_inner(method)
        finally:
            self._record()

    def _forward_inner(self, method):
        length = int(self.headers.get("Content-Length", 0))
        payload = self.rfile.read(length) if length else None

        is_completion = method == "POST" and self.path.endswith(("/chat/completions", "/completions"))
        requested_model = None
        remote = None
        companion = None
        body_json = None
        if is_completion and payload:
            try:
                body_json = json.loads(payload)
                requested_name = (body_json.get("model") or "").strip()
                preset = PRESETS.get(requested_name)
                if preset:
                    requested_name = PRESETS.apply(preset, body_json)
                    self._extra_headers["X-LocalLLM-Preset"] = preset["name"]
                remote = remotes.get(requested_name)
                companion = None if remote else companions.get(requested_name)
                if companion:
                    requested_model = companion.model
                    body_json["model"] = companion.model
                elif remote:
                    # Forward to the remote machine's own model id (if given), else pass the name through.
                    body_json["model"] = remote.get("model") or requested_name
                    requested_model = requested_name
                else:
                    requested_model = resolve_model(requested_name)
                    # mlx_lm.server reads "model" from the body and will try to (re)load whatever
                    # string is there, so rewrite it to the real HF repo id before forwarding.
                    body_json["model"] = requested_model
                payload = json.dumps(body_json).encode()
            except json.JSONDecodeError:
                body_json = None

        if is_completion:
            self._rec = {"model": requested_model or "unknown", "prompt": 0, "completion": 0, "status": "error",
                         "queue_ms": 0, "attempts": 0, "stream": False, "estimated": False,
                         "client": self._caller_label(),
                         "backend": "remote" if remote else ("companion" if companion else None)}

        # ---- remote models: single pass-through, the remote machine manages itself
        if remote is not None:
            outcome = self._proxy_once(f"http://{remote['host']}:{remote['port']}", method, payload)
            self._finish_remote(outcome)
            return

        # ---- companion (small, always-loaded) models: their own server, no queue, no switching
        if companion is not None:
            if companion.state != "ready":
                self._error(503, f"{companion.model} is not ready ({companion.state}"
                                 f"{': ' + companion.error if companion.error else ''}).", "model_not_ready",
                            code="companion_" + companion.state, retry_after=15)
                if self._rec:
                    self._rec["status"] = "rejected"
                return
            if companion.translator and body_json is not None:
                new, info = translation.prepare(body_json, TRANSLATE_DEFAULT_PAIR)
                if new is None:
                    if self._rec:
                        self._rec["status"] = "rejected"
                    self._error(400, info, "invalid_request_error", code="nothing_to_translate")
                    return
                payload = json.dumps(new).encode()
                self._extra_headers.update({"X-Translate-Source": info["source"], "X-Translate-Target": info["target"]})
            companion.begin()
            try:
                outcome = self._proxy_once(companion.url, method, payload)
            finally:
                companion.end()
            self._finish_remote(outcome)
            return

        # ---- other local paths (e.g. GET /v1/whatever): no queue, no retries
        if not is_completion:
            if manager.status()["state"] != "ready":
                self._error(503, "No model currently loaded or it is still starting.", "no_model", retry_after=30)
                return
            outcome = self._proxy_once(UPSTREAM, method, payload)
            self._finish_simple(outcome)
            return

        # ---- local completions: admission control, FIFO queue, recovery-aware retries
        self._forward_local(method, payload, body_json, requested_model)

    def _finish_simple(self, outcome):
        kind = outcome[0]
        if kind == "http_error":
            self._send_http_error(outcome)
        elif kind == "error_before":
            self._error(502, f"Upstream error: {outcome[1]}", "bad_gateway")
        elif kind == "error_mid" and outcome[2]:
            self._end_broken_stream(f"Upstream connection lost: {outcome[1]}")

    def _finish_remote(self, outcome):
        kind = outcome[0]
        if kind == "done":
            self._note_done(outcome)
        elif kind == "client_gone":
            self._rec["status"] = "client_gone"
        elif kind == "error_before":
            self._error(502, f"Remote model unreachable: {outcome[1]}", "bad_gateway")
        else:
            self._finish_simple(outcome)

    def _send_http_error(self, outcome):
        _, status, headers, body = outcome
        if getattr(self, "_rec", None):
            self._rec["status"] = "rejected" if status < 500 else "error"
        if getattr(self, "_headers_sent", False):
            self._error(status, body.decode("utf-8", "replace")[:2000], "upstream_error")
            return
        try:
            self.send_response(status)
            for k, v in headers:
                if k.lower() not in ("content-length", "transfer-encoding", "connection"):
                    self.send_header(k, v)
            self._cors_headers()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionError, OSError):
            pass

    def _fit_to_context(self, body_json, model, force_target=None):
        """Compact the conversation if it is (nearly) too long, then cap max_tokens to what fits.
        Mutates body_json. Returns (ok, error message or info)."""
        rec = self._rec
        profile = manager.get_profile(model)
        limit = profile["max_context_tokens"]
        ratio = manager.astate.token_ratio(model)
        if AUTO_COMPACT or force_target:
            soft = profile.get("reuse_context_tokens") if COMPACT_FOR_CACHE else None
            result = compactor.compact(body_json, limit, ratio, force_target=force_target, soft_limit=soft)
            if result:
                body_json["messages"] = result["messages"]
                self._extra_headers["X-Context-Compacted"] = (
                    f"removed={result['removed']}; tokens_before={result['before']}; tokens_after={result['after']}")
                rec["compacted"] = result
                if not result["reused"]:
                    manager._event(
                        f"conversation compacted to fit the {limit}-token context: {result['removed']} older messages "
                        f"replaced by a summary note" + (", long messages shortened" if result["truncated"] else "")
                        + f" (about {result['before']} -> {result['after']} tokens)")
        raw = mlx_profile.estimate_prompt_tokens(body_json)
        rec["prompt_raw_est"] = raw          # compared with the real count afterwards (calibration)
        rec["prompt"] = int(raw * ratio)
        self._extra_headers["X-Context-Limit"] = str(limit)
        return mlx_profile.clamp_request(body_json, profile, ratio)

    def _add_reply_hint(self, body_json, model, asked):
        """Tell the model how long its reply may be (reply_budget.py). Added after compaction, which must see
        the conversation as the client sent it, and dropped again if the note itself wouldn't fit."""
        messages = body_json.get("messages")
        if not isinstance(messages, list):
            return
        original = list(messages)
        if not reply_budget.add_hint(body_json, asked):
            return
        ok, _ = mlx_profile.clamp_request(body_json, manager.get_profile(model), manager.astate.token_ratio(model))
        if not ok:
            body_json["messages"] = original

    def _context_error(self, message):
        """context_length_exceeded as JSON, or as a final SSE event if the stream already started."""
        if self._rec:
            self._rec["status"] = "rejected"
        self._error(400, message, "invalid_request_error", code="context_length_exceeded")

    def _forward_local(self, method, payload, body_json, requested_model):
        rec = self._rec
        if not catalog.is_enabled(requested_model):
            rec["status"] = "rejected"
            self._error(404, f"Model '{requested_model}' is disabled on this machine. Use another model, or "
                             f"leave out \"model\" to use the default ({catalog.default()}).",
                        "invalid_request_error", code="model_disabled")
            return
        if REQUIRE_DOWNLOADED and requested_model != manager.current_model and not manager.is_downloaded(requested_model):
            # Otherwise mlx_lm.server would start downloading tens of GB on its own and keep the
            # request (and every other one) waiting for up to LOAD_TIMEOUT.
            rec["status"] = "rejected"
            self._error(404, f"Model '{requested_model}' is not downloaded on this machine. Download it from the "
                             f"dashboard (Models), or leave out \"model\" to use the default ({catalog.default()}).",
                        "invalid_request_error", code="model_not_downloaded")
            return
        translator = body_json is not None and manager.is_translator(requested_model)
        if translator:
            new, info = translation.prepare(body_json, TRANSLATE_DEFAULT_PAIR)
            if new is None:
                rec["status"] = "rejected"
                self._error(400, info, "invalid_request_error", code="nothing_to_translate")
                return
            body_json.clear()
            body_json.update(new)
            self._extra_headers.update({"X-Translate-Source": info["source"], "X-Translate-Target": info["target"]})
        vision = body_json is not None and mlx_profile.count_images(body_json) > 0
        if vision:
            rec["images"] = mlx_profile.count_images(body_json)
            if not (VISION_MODE and os.path.exists(VISION_SERVER_BIN)):
                rec["status"] = "rejected"
                self._error(400, "This request has images, but image input is not set up on this machine "
                                 "(mlx_vlm.server not installed or vision_mode is off).",
                            "invalid_request_error", code="images_not_supported")
                return
            if not manager.supports_vision(requested_model):
                rec["status"] = "rejected"
                self._error(400, f"Model '{requested_model}' cannot read images (it has no vision encoder). "
                                 "Send text only, or use a vision-language model.",
                            "invalid_request_error", code="images_not_supported")
                return
        # Admission control: refuse (cleanly) what would exceed the memory budget, and cap
        # max_tokens to what still fits, instead of letting the GPU run out of memory.
        if body_json is not None:
            ok, err, kind = manager.ensure_model(requested_model, wait=RECOVERY_WAIT, vision=vision)
            if not ok:
                rec["status"] = "rejected" if kind == "busy" else "error"
                self._error(409 if kind == "busy" else 503, err,
                            "model_busy" if kind == "busy" else "model_unavailable",
                            retry_after=None if kind == "busy" else 60)
                return
            asked = (body_json.get("max_tokens") or body_json.get("max_completion_tokens")
                     or manager.get_profile(requested_model)["default_max_tokens"])  # before it is capped
            ok, info = self._fit_to_context(body_json, requested_model)
            if not ok:
                rec["status"] = "rejected"
                self._error(400, info, "invalid_request_error", code="context_length_exceeded")
                return
            if REPLY_BUDGET_HINT and not translator:  # a system note would become a second user turn there
                self._add_reply_hint(body_json, requested_model, asked)
            # e.g. OpenCode's "high" on a template that only knows low/medium/xhigh would fail the whole request
            note = reasoning.normalize(body_json, manager.reasoning_efforts(requested_model))
            if note:
                self._extra_headers["X-LocalLLM-Note"] = note
            rec["thinking"] = reasoning.effective(body_json, manager.thinking_info(requested_model))
            payload = json.dumps(body_json).encode()

        reserved = None
        # A model with a drafter runs one request at a time (speculative decoding doesn't batch). Its callers wait
        # in our own line (visible as "queued", cheap to leave) instead of being handed to the model server, where
        # a second request would sit invisibly behind the first.
        # In the gentler performance modes requests wait in line (never a "busy" answer): see performance.py.
        if REJECT_WHEN_BUSY and not manager.drafter(requested_model) and not perf.effective()["serial"]:
            # Admit by capacity: several small requests may run together, a big one runs alone.
            # A caller that doesn't fit is told so right away instead of waiting (possibly many
            # minutes) behind a long request.
            profile = manager.get_profile(requested_model)
            budget = profile["max_context_tokens"]
            reserved = budget if body_json is None else min(
                budget, rec.get("prompt", 0) + min(int(body_json.get("max_tokens") or 0), RESERVE_OUTPUT_TOKENS))
            if not capacity.try_admit(reserved, budget, MAX_CONCURRENT, manager.under_memory_pressure()):
                rec["status"] = "rejected"
                self._error(429, "The local model is busy with other requests and has no spare capacity "
                                 f"for this one right now. Please try again in about {BUSY_RETRY_AFTER} seconds.",
                            "model_busy", code="server_busy", retry_after=BUSY_RETRY_AFTER)
                return
        elif not gate.acquire(abort=lambda: client_gone(self.connection)):
            rec["status"] = "client_gone"
            return  # client gave up while queued; don't spend a generation on it
        rec["queue_ms"] = int((time.time() - self._t0) * 1000)  # time spent waiting for the model / our turn
        try:
            last_problem = "model unavailable"
            refusals = 0
            for attempt in range(1, MAX_ATTEMPTS + 1):
                ok, err, kind = manager.ensure_model(requested_model, wait=RECOVERY_WAIT, vision=vision)
                if not ok:
                    rec["status"] = "rejected" if kind == "busy" else "error"
                    self._error(409 if kind == "busy" else 503, err,
                                "model_busy" if kind == "busy" else "model_unavailable",
                                retry_after=None if kind == "busy" else 60)
                    return
                rec["attempts"] = attempt
                rec["backend"] = manager.current_backend
                send = payload
                if body_json is not None and manager.current_backend == "vlm":
                    extra = {}
                    if MODEL_SAMPLING_DEFAULTS:
                        # mlx_vlm.server ignores generation_config.json: add the model's own sampling
                        # settings unless the client chose its own.
                        extra = {k: v for k, v in mlx_profile.read_generation_values(requested_model).items()
                                 if k not in body_json}
                    if "thinking_budget" not in body_json:
                        # Stop the model thinking in time to leave room for its answer: mlx_vlm forces
                        # "</think>" once this many thinking tokens have been written.
                        budget = reply_budget.thinking_budget(body_json.get("max_tokens"), THINKING_BUDGET_PCT,
                                                              MIN_ANSWER_TOKENS)
                        if budget:
                            extra["thinking_budget"] = budget
                    if extra:
                        send = json.dumps(dict(body_json, **extra)).encode()
                try:
                    turn = perf.before_request(abort=lambda: client_gone(self.connection))
                except TimeoutError:
                    rec["status"] = "client_gone"
                    return
                epoch = manager.mark_start()
                try:
                    outcome = self._proxy_once(UPSTREAM, method, send, track=manager.touch, epoch=epoch)
                finally:
                    manager.mark_done()
                    perf.after_request(turn)
                kind = outcome[0]
                if self._client_left and kind != "done":
                    rec["status"] = "client_gone"  # nobody is waiting: no retry, and never count it as a failure
                    manager._log("client disconnected before its reply was ready")
                    return
                if kind == "done":
                    self._note_done(outcome)
                    return
                if kind == "client_gone":
                    rec["status"] = "client_gone"
                    manager._log("client disconnected mid-request; model left running")
                    return
                if kind == "refused":
                    # Not a crash: the model server has less free memory than our profile assumed (other
                    # apps, fragmentation). Lower the limit, shorten the conversation, and try once more.
                    sent = int(rec.get("prompt") or 0)
                    backend = manager.current_backend
                    gpu_oom = _is_metal_oom(outcome[1])
                    if gpu_oom:
                        # The GPU ran out of memory mid-prompt: start the model server afresh (no crash counted,
                        # nothing else is running: a long prompt runs alone) before anything is sent to it again.
                        manager.note_context_refusal(requested_model, backend, sent, gpu_oom=True)
                        manager.restart("GPU out of memory on a long prompt", epoch=epoch, crash=False, kind="oom")
                    if body_json is None or refusals >= 1:
                        limit = manager.get_profile(requested_model)["max_context_tokens"]
                        self._context_error(mlx_profile.context_exceeded_message(limit, sent))
                        return
                    refusals += 1
                    if not gpu_oom:
                        manager.note_context_refusal(requested_model, backend, sent)
                    ok, info = self._fit_to_context(body_json, requested_model)
                    if not ok:
                        self._context_error(info)
                        return
                    payload = json.dumps(body_json).encode()
                    continue
                if kind == "http_error":
                    status = outcome[1]
                    if status >= 500:
                        manager.upstream_failed(epoch, f"HTTP {status}")
                        if manager.epoch != epoch and attempt < MAX_ATTEMPTS:
                            last_problem = f"HTTP {status}"
                            continue  # the model was restarted: try again once it's back
                    self._send_http_error(outcome)
                    return
                if kind == "error_mid":
                    rec["stream"] = bool(outcome[2])
                    manager.upstream_failed(epoch, f"connection lost mid-reply: {outcome[1]}")
                    if outcome[2]:
                        self._end_broken_stream(
                            "The model stopped responding mid-reply and is being restarted automatically. "
                            "Please retry the request.")
                    return
                # error_before: nothing reached the client yet, so retrying is invisible to it
                last_problem = str(outcome[1])
                manager.upstream_failed(epoch, f"upstream error: {last_problem}")
                manager._log(f"request attempt {attempt}/{MAX_ATTEMPTS} failed ({last_problem}); will retry after recovery")
            self._error(503, f"The model could not complete the request after {MAX_ATTEMPTS} attempts "
                             f"(last problem: {last_problem}). It is being recovered automatically; retry shortly.",
                        "model_unavailable", retry_after=60)
        finally:
            if reserved is not None:
                capacity.release(reserved)
            else:
                gate.release()


class RateLimiter:
    """Requests per minute per API-key label (sliding 60 s window). A key without a limit is never limited."""

    def __init__(self):
        self.lock = threading.Lock()
        self.hits = {}

    def allow(self, label, rpm):
        if not rpm:
            return True
        now = time.time()
        with self.lock:
            q = [t for t in self.hits.get(label, []) if now - t < 60]
            if len(q) >= rpm:
                self.hits[label] = q
                return False
            q.append(now)
            self.hits[label] = q
            return True


limiter = RateLimiter()

# Effective values of settings whose default depends on this Mac (shown on the Settings page).
_COMPUTED = {"name": lambda: MACHINE_NAME, "server_bin": lambda: MLX_SERVER_BIN,
             "vision_server_bin": lambda: VISION_SERVER_BIN, "mlx_python": lambda: MLX_PYTHON,
             "companion_base_port": lambda: COMPANION_BASE_PORT, "apc_reserve_gib": lambda: round(APC_RESERVE_GIB, 2)}
_SECRET = {"api_keys"}


def settings_view(editable=False):
    """Every setting with its effective value and where it came from (env > config.json > default)."""
    try:
        with open(CONFIG_PATH) as f:
            on_disk = json.load(f)
    except (OSError, ValueError):
        on_disk = {}
    items = []
    for d in settings_registry.as_dicts():
        k = d["key"]
        env = os.environ.get("LLM_SERVER_" + k.upper())
        if env not in (None, ""):
            source, value = "env", env
        elif k in _CONFIG:
            source, value = "config", _CONFIG[k]
        else:
            source = "default"
            value = _COMPUTED[k]() if k in _COMPUTED else d["default"]
        saved = on_disk.get(k)
        pending = (on_disk.get(k) != _CONFIG.get(k)) and source != "env"
        if k in _SECRET:  # never send keys to the browser: only how many and their labels
            value = {"keys": len(API_KEYS), "labels": sorted(set(API_KEYS.values()))}
            saved = None
        items.append(dict(d, value=value, source=source, saved=saved, pending=pending,
                          readonly=(source == "env" or k in _SECRET)))
    return {"config_path": CONFIG_PATH, "editable": editable, "groups": settings_registry.GROUPS,
            "settings": items, "restart_needed": any(i["pending"] for i in items)}


def _lan_address():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # no packet is sent; picks the interface used for the LAN
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return None


def connect_info():
    """What a client needs to connect: base URLs, whether a key is needed, model ids (for the Connect panel)."""
    local_name = None
    try:
        out = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True, timeout=3)
        local_name = out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    lan = LISTEN_HOST not in ("127.0.0.1", "localhost", "::1")
    urls = [f"http://localhost:{LISTEN_PORT}/v1"]
    if lan and local_name:
        urls.append(f"http://{local_name}.local:{LISTEN_PORT}/v1")
    ip = _lan_address() if lan else None
    if ip:
        urls.append(f"http://{ip}:{LISTEN_PORT}/v1")
    st = manager.status()
    return {"base_urls": urls, "lan": lan, "key_required": bool(API_KEYS), "default_model": catalog.default(),
            "loaded": st["current_model"], "context_length": st.get("max_context_tokens"),
            "presets": [p["id"] for p in PRESETS.list()],
            "models": [m["id"] for m in ProxyHandler._models_list(None)["data"]]}


def recommended_models():
    """Starter models for this Mac's memory, marked fits / tight / too big (Models card on the dashboard)."""
    hw = manager.hw or manager._hardware()
    gpu = hw.get("gpu_limit") or 0
    out = []
    for m in RECOMMENDED_MODELS:
        need = m["gib"] * 1024 ** 3
        fit = "fits" if need < gpu * 0.6 else "tight" if need < gpu * FIT_SHARE else "too_big"
        out.append(dict(m, fit=fit, downloaded=model_catalog.local_model_info(m["id"])["downloaded"]))
    return {"gpu_limit_gib": round(gpu / 1024 ** 3, 1), "models": out}


# Starter list for the dashboard. Sizes are the download size (≈ memory for the weights), in GiB.
RECOMMENDED_MODELS = [
    {"id": "mlx-community/Qwen3-4B-Instruct-2507-4bit", "gib": 2.1, "use": "Fast everyday chat and summaries; any Mac"},
    {"id": "mlx-community/Qwen3-8B-4bit", "gib": 4.3, "use": "Good all-rounder for 16 GB Macs"},
    {"id": "mlx-community/gemma-3-12b-it-qat-4bit", "gib": 7.5, "use": "Chat and images (vision) on 16-24 GB"},
    {"id": "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit", "gib": 16.0, "use": "Fast MoE (3B active), 32 GB and up"},
    {"id": "mlx-community/Qwen3.8-27B-4bit", "gib": 15.0, "use": "Coding and agents, sees images; tested on M1 Pro 32 GB"},
    {"id": "mlx-community/Qwen3.8-27B-8bit", "gib": 27.5, "use": "Best quality 27B; tested on M5 Pro 64 GB"},
    {"id": "mlx-community/Qwen2.5-0.5B-Instruct-4bit", "gib": 0.3, "use": "Tiny companion for quick tasks"},
]


class ProxyServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128

    def handle_error(self, request, client_address):
        # A client that hangs up mid-reply is normal (agents cancel, browsers reload): no traceback in the log.
        e = sys.exc_info()[1]
        if isinstance(e, (ConnectionError, TimeoutError)) or (isinstance(e, OSError) and e.errno == errno.ENOTCONN):
            return
        super().handle_error(request, client_address)


_PORT_KEYS = ("listen_port", "upstream_port", "companion_base_port")


def _port_free(port, host="127.0.0.1"):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def _check_ports(changes):
    """Refuse port settings that would leave the server unable to start after the restart: out of range, the same
    port twice, or already taken by another program. Raises ValueError with a message for the Settings card."""
    if not any(k in changes for k in _PORT_KEYS + ("listen_host",)):
        return
    current = {"listen_port": LISTEN_PORT, "upstream_port": UPSTREAM_PORT, "companion_base_port": COMPANION_BASE_PORT}
    new = dict(current)
    for k in _PORT_KEYS:
        if k in changes:
            v = settings_registry.coerce(k, changes[k])
            if k == "companion_base_port" and v is None:
                v = new["upstream_port"] + 1  # back to the default
            new[k] = v if v is not None else settings_registry.BY_KEY[k][1]
    comp_explicit = (os.environ.get("LLM_SERVER_COMPANION_BASE_PORT") or "companion_base_port" in _CONFIG
                     or changes.get("companion_base_port") not in (None, ""))
    if not comp_explicit:
        new["companion_base_port"] = new["upstream_port"] + 1  # the default follows upstream_port
    for k, v in new.items():
        if not 1024 <= int(v) <= 65535:
            raise ValueError(f"{k} must be between 1024 and 65535 (got {v}).")
    used = {new["listen_port"]: "listen_port", new["upstream_port"]: "upstream_port"}
    if len(used) < 2:
        raise ValueError("listen_port and upstream_port must be different ports.")
    for i in range(len(COMPANION_MODELS)):
        p = new["companion_base_port"] + i
        if p in used:
            raise ValueError(f"companion port {p} (companion_base_port + {i}) is already used by {used[p]}.")
    host = changes.get("listen_host") or LISTEN_HOST
    # Ports this server holds right now are fine: they are released by the restart.
    ours = {LISTEN_PORT, UPSTREAM_PORT} | {COMPANION_BASE_PORT + i for i in range(len(COMPANION_MODELS))}
    wanted = [(new["listen_port"], host, "listen_port"), (new["upstream_port"], "127.0.0.1", "upstream_port")]
    wanted += [(new["companion_base_port"] + i, "127.0.0.1", "companion port") for i in range(len(COMPANION_MODELS))]
    for port, h, what in wanted:
        if port not in ours and not _port_free(port, "0.0.0.0" if h in ("0.0.0.0", "") else "127.0.0.1"):
            raise ValueError(f"Port {port} ({what}) is already in use by another program on this Mac. Pick another.")


def _port_after_restart():
    """The port the server will listen on once restarted (an environment variable wins over config.json)."""
    if os.environ.get("LLM_SERVER_LISTEN_PORT"):
        return LISTEN_PORT
    try:
        with open(CONFIG_PATH) as f:
            return int(json.load(f).get("listen_port") or 8080)
    except (OSError, ValueError, TypeError):
        return LISTEN_PORT


def _restart_self():
    """Stop the model cleanly and start this server again in the same process (new settings apply)."""
    time.sleep(0.5)  # let the HTTP answer go out
    manager._log("restarting the server to apply new settings")
    store.log_event("start", "server restarting to apply settings")
    manager.shutdown()
    companions.shutdown()
    os.execv(sys.executable, [sys.executable] + sys.argv)


def _graceful_exit(signum, frame):
    manager._log(f"proxy received signal {signum}; stopping model and exiting")
    manager.shutdown()
    companions.shutdown()
    os._exit(0)


if __name__ == "__main__":
    store.init()
    store.prune()
    kill_stale_upstream()
    signal.signal(signal.SIGTERM, _graceful_exit)
    signal.signal(signal.SIGINT, _graceful_exit)
    store.log_event("start", "proxy started")
    _lm_model_types()  # once, before the lock-holding code paths ask which backend a model needs
    manager.start(catalog.default())
    companions.start()
    updater.resume()  # just switched to a new mlx-lm / mlx-vlm? check it, roll back if it fails
    server_updater.resume()  # just updated this server's own files? same
    threading.Thread(target=daily_scheduler, daemon=True).start()
    server = ProxyServer((LISTEN_HOST, LISTEN_PORT), ProxyHandler)
    server.serve_forever()
