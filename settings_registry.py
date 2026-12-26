"""Every setting LocalLLMServer understands, in one place.

server.py reads settings with `_env(NAME, default)`: the environment variable LLM_SERVER_<NAME> wins, then the key
<name> in config.json, then the default. This table documents them, drives the Settings page on the dashboard
(GET/POST /admin/settings) and `tools/gen_config_docs.py`. tests/test_settings.py checks that every `_env(...)` in
server.py is listed here with the same default, so the table cannot drift from the code.

Each entry: key (lower case, as in config.json), default, type, group, level, doc.
  type:  "str" | "int" | "float" | "bool" | "choice:<a>|<b>" | "json" (a list or an object)
  level: "basic" (shown first on the Settings page) or "advanced"
"""

import json
import os
import tempfile

GROUPS = [
    ("general", "General"),
    ("models", "Models"),
    ("presets", "Presets & access"),
    ("memory", "Memory & context"),
    ("concurrency", "Concurrency"),
    ("speed", "Speed (drafter, caches)"),
    ("replies", "Long conversations & replies"),
    ("vision", "Images"),
    ("companions", "Companion models"),
    ("reliability", "Reliability & watchdog"),
    ("performance", "Performance modes"),
    ("updates", "Runtime updates (mlx-lm, mlx-vlm)"),
    ("paths", "Paths & binaries"),
]

# Defaults that depend on the machine are given as None and described in the doc.
SETTINGS = [
    # ---- general
    ("name", None, "str", "general", "basic", "Name shown on the dashboard and to clients (default: the Mac's hostname)."),
    ("listen_host", "127.0.0.1", "str", "general", "basic",
     "Address to listen on. 127.0.0.1 = this Mac only; 0.0.0.0 = every machine on your network."),
    ("listen_port", 8080, "int", "general", "basic",
     "Port for the API, chat page and dashboard. After changing it, update the apps (and any router) that use this server."),
    ("keep_awake", 1, "bool", "general", "basic", "Keep the Mac from idle-sleeping while requests run."),
    ("keep_awake_grace", 600, "int", "general", "advanced", "Seconds to stay awake after the last request."),
    ("daily_load_hour", 18, "int", "general", "advanced", "Hour (local time) to reload the default model if it was unloaded."),
    ("daily_load_minute", 0, "int", "general", "advanced", "Minute for the daily reload."),
    ("sample_interval", 30, "int", "general", "advanced", "Seconds between health samples for the dashboard charts."),
    ("log_max_mb", 20, "int", "general", "advanced",
     "Rotate each model-server log once it passes this many MB."),
    ("log_keep", 3, "int", "general", "advanced", "Old log copies kept when rotating (.1 is the newest)."),
    ("vlm_log_progress_interval", 200, "int", "general", "advanced",
     "mlx-vlm writes a progress line every this many tokens (its own default, 10, fills the log)."),

    # ---- models
    ("default_model", "mlx-community/Qwen2.5-7B-Instruct-4bit", "str", "models", "basic",
     "Model loaded at start. The dashboard's choice (saved in models.json) wins once made."),
    ("model_aliases", {}, "json", "models", "basic",
     'Short names for models, e.g. {"qwen": "mlx-community/Qwen3.8-27B-4bit"}.'),
    ("require_downloaded", 1, "bool", "models", "basic",
     "Refuse requests for models that aren't fully downloaded (no surprise 30 GB downloads)."),
    ("hf_offline", 1, "bool", "models", "advanced",
     "With require_downloaded: load models without asking Hugging Face for updates first (faster, works offline)."),
    ("idle_switch_seconds", 300, "int", "models", "basic",
     "A request for another model waits until the loaded one has been idle this long."),
    ("eager_switch_models", [], "json", "models", "advanced",
     "Models that may replace the loaded one as soon as nothing is running (no idle wait)."),
    ("return_to_default_seconds", 0, "int", "models", "advanced",
     "After this long idle on a non-default model, load the default again (0 = off)."),
    ("model_sampling_defaults", 1, "bool", "models", "advanced",
     "Use each model's own generation_config.json (temperature, top_p, ...) when the request gives none."),
    ("translate_default_pair", "en,fi", "str", "models", "advanced",
     "Translation models: language pair used when the request names none, e.g. \"en,de\"."),

    # ---- presets & access
    ("presets", {}, "json", "presets", "basic",
     "Named presets that act like extra models: a model plus defaults (system_prompt, temperature, top_p, "
     "max_tokens, thinking, reasoning_effort). The request's own values win. See README \"Presets\"."),
    ("api_keys", {}, "json", "presets", "basic",
     'Optional API keys, {"<key>": "<label>"}. Empty = no key needed. When set, /v1/* and every admin '
     "change need \"Authorization: Bearer <key>\"; usage is recorded per label."),

    # ---- memory & context
    ("max_gpu_gib", 0, "float", "memory", "basic",
     "Cap on memory the model may use, in GiB (0 = MLX's own limit, about 75% of RAM)."),
    ("kv_bits", 0, "json", "memory", "basic",
     'KV-cache quantization on mlx-vlm: 0 = off, 8 = about twice the context. A number or {"<model>": 8}.'),
    ("reserve_output_tokens", 4096, "int", "memory", "advanced", "Reply length assumed when budgeting a request's memory."),
    ("memory_pressure_pct", 92, "int", "memory", "advanced",
     "Model memory above this % of the GPU limit => no second request at the same time."),
    ("prompt_cache_size", 1, "int", "memory", "advanced", "Conversations mlx-lm keeps cached (each can be several GB)."),
    ("cache_idle_restart", 600, "int", "memory", "advanced",
     "Idle this long (s) => restart mlx-lm to free its prompt cache (0 = off)."),
    ("cache_idle_min_gib", 1.0, "float", "memory", "advanced", "...only if the cache holds at least this many GiB."),
    ("apc_reserve_gib", 3.0, "float", "memory", "advanced",
     "Memory (GiB) mlx-vlm's prefix cache keeps free (its own default is 10% of GPU memory)."),

    # ---- concurrency
    ("max_concurrent", 2, "int", "concurrency", "basic", "Most requests generated at the same time (memory permitting)."),
    ("reject_when_busy", 1, "bool", "concurrency", "basic",
     "1 = admit by memory capacity and answer 429 when full; 0 = queue strictly one at a time."),
    ("busy_retry_after", 60, "int", "concurrency", "advanced", "Retry-After seconds sent with a 429 busy answer."),
    ("abandon_grace", 15, "int", "concurrency", "advanced", "Client gone this long (s) => cancel its generation."),

    # ---- speed
    ("draft_models", {}, "json", "speed", "basic",
     'Speculative decoding: {"<model>": "<drafter folder>"} (see tools/make_mtp_drafter.py). About 2x faster writing.'),
    ("drafter_mode", "on", "choice:on|off", "speed", "basic",
     "on: a model with a drafter uses it (one request at a time). off: no drafter, max_concurrent at once."),
    ("vlm_prefix_cache", 1, "bool", "speed", "advanced", "mlx-vlm prefix cache: reuse earlier turns of a conversation."),

    # ---- replies
    ("auto_compact", 1, "bool", "replies", "basic",
     "Shorten conversations that outgrow the context window instead of refusing them."),
    ("compact_trigger_pct", 85, "int", "replies", "advanced", "Compact once the prompt passes this % of the context."),
    ("compact_target_pct", 55, "int", "replies", "advanced", "...down to this % of the context."),
    ("compact_for_cache", 1, "bool", "replies", "advanced",
     "On mlx-vlm, compact already at the longest conversation the prefix cache can reuse (fast turns)."),
    ("reply_budget_hint", 1, "bool", "replies", "basic",
     "Tell the model how long its reply may be, so it doesn't run out mid-thought."),
    ("thinking_budget_pct", 75, "int", "replies", "basic",
     "mlx-vlm: end the model's thinking after this % of max_tokens (0 = off)."),
    ("min_answer_tokens", 1024, "int", "replies", "advanced", "...always leaving at least this many tokens for the answer."),

    # ---- vision
    ("vision_mode", 1, "bool", "vision", "basic", "Serve image requests (switches the model to mlx-vlm). 0 = refuse them."),
    ("vision_idle_seconds", 300, "int", "vision", "advanced", "Idle time before switching back from mlx-vlm to mlx-lm."),
    ("vision_max_pixels", 4194304, "int", "vision", "advanced", "Images are downscaled to at most this many pixels."),
    ("vision_thinking", 1, "bool", "vision", "advanced", "Thinking on by default for image requests (as on mlx-lm)."),

    # ---- companions
    ("companion_models", [], "json", "companions", "basic",
     "Small models kept loaded beside the main one (own ports), answering at once, e.g. a 0.5B for quick tasks."),
    ("companion_base_port", None, "int", "companions", "advanced", "First companion port (default: upstream_port + 1)."),
    ("companion_concurrency", 4, "int", "companions", "advanced", "Parallel generations per companion."),
    ("companion_max_tokens", 2048, "int", "companions", "advanced", "Default max_tokens for companions."),
    ("companion_cache_bytes", 536870912, "int", "companions", "advanced", "Prompt-cache size per companion, in bytes."),

    # ---- reliability
    ("load_timeout", 900, "int", "reliability", "advanced", "Max seconds for a model to load."),
    ("recovery_wait", 900, "int", "reliability", "advanced", "How long a request waits for the model to come back."),
    ("max_attempts", 4, "int", "reliability", "advanced", "Tries per request across model crashes."),
    ("stall_seconds", 3600, "int", "reliability", "advanced",
     "No output and no log activity this long => the model is hung and is restarted."),
    ("canary_interval", 600, "int", "reliability", "advanced", "Seconds between idle health checks (a tiny completion)."),
    ("canary_timeout", 180, "int", "reliability", "advanced", "Timeout of that health check."),
    ("quick_crash_seconds", 120, "int", "reliability", "advanced", "A crash sooner than this after start counts as unstable."),
    ("backoff_cap", 300, "int", "reliability", "advanced", "Longest wait (s) between restarts after repeated crashes."),
    ("supervise_interval", 3.0, "float", "reliability", "advanced", "Watchdog tick in seconds."),

    # ---- performance
    ("performance_mode", "max", "choice:max|balanced|power_save|auto", "performance", "basic",
     "How much of the Mac the model may use. max: everything. balanced: about 60% speed (paused part of every "
     "second), one request at a time. power_save: background priority, your own apps always go first (about 40%). auto: max "
     "while you are away, balanced while you use the Mac. The dashboard's choice (saved in performance.json) wins."),
    ("balanced_duty_pct", 70, "int", "performance", "advanced",
     "Balanced: share of time (%) the model may run while it answers (it is paused the rest)."),
    ("power_save_duty_pct", 100, "int", "performance", "advanced",
     "Power save: share of time (%) the model may run while it answers, on top of background priority (100 = only "
     "background priority, about 40% of max speed on an M5 Pro)."),
    ("throttle_duty_pct", 25, "int", "performance", "advanced",
     "\"Give me my Mac back\" (throttle): share of time (%) the model may run while it answers."),
    ("throttle_hold_seconds", 300, "int", "performance", "advanced",
     "Throttle: a new request waits up to this long (s) for the throttle to end before it is answered (slowly). "
     "Keep it below your apps' timeouts. 0 = answer at once, slowly."),
    ("auto_idle_seconds", 120, "int", "performance", "advanced",
     "Auto mode: no keyboard or mouse input for this long counts as away (full speed)."),

    # ---- runtime updates
    ("runtime_updates", "notify", "choice:off|notify|auto", "updates", "basic",
     "New mlx-lm / mlx-vlm releases. notify: check daily and show them on the dashboard (one click to update). "
     "auto: also install them in the daily window. Each update is installed next to the current version, checked "
     "with the loaded model and rolled back by itself if that check fails."),
    ("runtime_update_hour", 4, "int", "updates", "advanced",
     "Hour (local time) of the daily check (and, in auto mode, the update). Pick a quiet hour."),
    ("runtime_verify_seconds", 1200, "int", "updates", "advanced",
     "After switching to a new version, how long the model may take to load and answer before it is rolled back."),
    ("server_update_repo", "", "str", "updates", "basic",
     "GitHub repository this server's new versions come from: its link (https://github.com/owner/name) or "
     '"owner/name". Empty = none (you can still update from a .zip on the dashboard). Checked daily; you choose when '
     "to update."),
    ("github_api_url", "https://api.github.com", "str", "updates", "advanced", "GitHub API address (tests only)."),
    ("pypi_url", "https://pypi.org/pypi/{package}/json", "str", "updates", "advanced",
     "Where new versions are looked up (tests only)."),

    # ---- paths
    ("upstream_port", 8090, "int", "paths", "advanced",
     "Port of the model server this one supervises (this Mac only). Change it if another program needs 8090."),
    ("data_dir", "~/Library/Application Support/LocalLLMServer", "str", "paths", "advanced",
     "Usage database, models.json, adaptive limits."),
    ("log_dir", "~/Library/Logs/LocalLLMServer", "str", "paths", "advanced", "Model-server logs."),
    ("server_bin", None, "str", "paths", "advanced", "mlx_lm.server executable (default: found on PATH / ~/.local/bin)."),
    ("vision_server_bin", None, "str", "paths", "advanced", "mlx_vlm.server executable."),
    ("mlx_python", None, "str", "paths", "advanced", "Python that has mlx installed (default: from server_bin's shebang)."),
    ("downloader", None, "str", "paths", "advanced", "Command used for model downloads (tests only)."),
    ("launchd_label", "com.localllm.server", "str", "paths", "advanced",
     "Name of the background service (launchd) that keeps this server running; used by Uninstall."),
    ("uv_bin", None, "str", "paths", "advanced", "uv executable used for runtime updates (default: found on PATH / ~/.local/bin)."),
]

BY_KEY = {s[0]: s for s in SETTINGS}


def as_dicts():
    return [{"key": k, "default": d, "type": t, "group": g, "level": lv, "doc": doc}
            for k, d, t, g, lv, doc in SETTINGS]


def coerce(key, value):
    """Validate a value for `key` from the Settings page. Returns the value to store; raises ValueError."""
    if key not in BY_KEY:
        raise ValueError(f"unknown setting '{key}'")
    typ = BY_KEY[key][2]
    if value is None or value == "":
        return None  # back to the default
    try:
        if typ == "int":
            return int(value)
        if typ == "float":
            return float(value)
        if typ == "bool":
            if isinstance(value, str):
                return 0 if value.strip().lower() in ("0", "false", "off", "no") else 1
            return 1 if value else 0
        if typ.startswith("choice:"):
            options = typ[7:].split("|")
            if value not in options:
                raise ValueError(f"must be one of {', '.join(options)}")
            return value
        if typ == "json":
            if isinstance(value, str):
                value = json.loads(value)
            if key == "kv_bits" and isinstance(value, (int, float)):
                return value
            if not isinstance(value, (list, dict)):
                raise ValueError("must be a JSON list or object")
            return value
        return str(value)
    except (TypeError, json.JSONDecodeError) as e:
        raise ValueError(f"{key}: {e}")
    except ValueError as e:
        raise ValueError(f"{key}: {e}")


def write_config(path, changes):
    """Merge {key: value} into config.json (None removes the key) atomically. Returns the new config."""
    try:
        with open(path) as f:
            cfg = json.load(f)
    except FileNotFoundError:
        cfg = {}
    for k, v in changes.items():
        v = coerce(k, v)
        if v is None:
            cfg.pop(k, None)
        else:
            cfg[k] = v
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=".config.", dir=d)
    with os.fdopen(fd, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)
    return cfg
