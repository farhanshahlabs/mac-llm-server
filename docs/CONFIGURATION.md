# Configuration reference

Generated from `settings_registry.py` by `tools/gen_config_docs.py`; do not edit by hand.

Each setting can be set in `config.json` (next to `server.py`) as `"<key>": value`, or as the
environment variable `LLM_SERVER_<KEY>` (upper case), which wins. The dashboard's **Settings** card
shows every setting with its current value and where it came from, and can edit `config.json`
(from the Mac itself only). Changes apply after a restart (a button on the same card).

## General

| Key | Default | Meaning |
|---|---|---|
| `name` | *(depends on the Mac)* | Name shown on the dashboard and to clients (default: the Mac's hostname). |
| `listen_host` | `"127.0.0.1"` | Address to listen on. 127.0.0.1 = this Mac only; 0.0.0.0 = every machine on your network. |
| `listen_port` | `8080` | Port for the API, chat page and dashboard. After changing it, update the apps (and any router) that use this server. |
| `keep_awake` | `1` | Keep the Mac from idle-sleeping while requests run. |
| `keep_awake_grace` | `600` | Seconds to stay awake after the last request. *(advanced)* |
| `daily_load_hour` | `18` | Hour (local time) to reload the default model if it was unloaded. *(advanced)* |
| `daily_load_minute` | `0` | Minute for the daily reload. *(advanced)* |
| `sample_interval` | `30` | Seconds between health samples for the dashboard charts. *(advanced)* |
| `log_max_mb` | `20` | Rotate each model-server log once it passes this many MB. *(advanced)* |
| `log_keep` | `3` | Old log copies kept when rotating (.1 is the newest). *(advanced)* |
| `vlm_log_progress_interval` | `200` | mlx-vlm writes a progress line every this many tokens (its own default, 10, fills the log). *(advanced)* |

## Models

| Key | Default | Meaning |
|---|---|---|
| `default_model` | `"mlx-community/Qwen2.5-7B-Instruct-4bit"` | Model loaded at start. The dashboard's choice (saved in models.json) wins once made. |
| `model_aliases` | `{}` | Short names for models, e.g. {"qwen": "mlx-community/Qwen3.8-27B-4bit"}. |
| `require_downloaded` | `1` | Refuse requests for models that aren't fully downloaded (no surprise 30 GB downloads). |
| `hf_offline` | `1` | With require_downloaded: load models without asking Hugging Face for updates first (faster, works offline). *(advanced)* |
| `idle_switch_seconds` | `300` | A request for another model waits until the loaded one has been idle this long. |
| `eager_switch_models` | `[]` | Models that may replace the loaded one as soon as nothing is running (no idle wait). *(advanced)* |
| `return_to_default_seconds` | `0` | After this long idle on a non-default model, load the default again (0 = off). *(advanced)* |
| `model_sampling_defaults` | `1` | Use each model's own generation_config.json (temperature, top_p, ...) when the request gives none. *(advanced)* |
| `translate_default_pair` | `"en,fi"` | Translation models: language pair used when the request names none, e.g. "en,de". *(advanced)* |

## Presets & access

| Key | Default | Meaning |
|---|---|---|
| `presets` | `{}` | Named presets that act like extra models: a model plus defaults (system_prompt, temperature, top_p, max_tokens, thinking, reasoning_effort). The request's own values win. See README "Presets". |
| `api_keys` | `{}` | Optional API keys, {"<key>": "<label>"}. Empty = no key needed. When set, /v1/* and every admin change need "Authorization: Bearer <key>"; usage is recorded per label. |

## Memory & context

| Key | Default | Meaning |
|---|---|---|
| `max_gpu_gib` | `0` | Cap on memory the model may use, in GiB (0 = MLX's own limit, about 75% of RAM). |
| `kv_bits` | `0` | KV-cache quantization on mlx-vlm: 0 = off, 8 = about twice the context. A number or {"<model>": 8}. |
| `reserve_output_tokens` | `4096` | Reply length assumed when budgeting a request's memory. *(advanced)* |
| `memory_pressure_pct` | `92` | Model memory above this % of the GPU limit => no second request at the same time. *(advanced)* |
| `prompt_cache_size` | `1` | Conversations mlx-lm keeps cached (each can be several GB). *(advanced)* |
| `cache_idle_restart` | `600` | Idle this long (s) => restart mlx-lm to free its prompt cache (0 = off). *(advanced)* |
| `cache_idle_min_gib` | `1.0` | ...only if the cache holds at least this many GiB. *(advanced)* |
| `apc_reserve_gib` | `3.0` | Memory (GiB) mlx-vlm's prefix cache keeps free (its own default is 10% of GPU memory). *(advanced)* |

## Concurrency

| Key | Default | Meaning |
|---|---|---|
| `max_concurrent` | `2` | Most requests generated at the same time (memory permitting). |
| `reject_when_busy` | `1` | 1 = admit by memory capacity and answer 429 when full; 0 = queue strictly one at a time. |
| `busy_retry_after` | `60` | Retry-After seconds sent with a 429 busy answer. *(advanced)* |
| `abandon_grace` | `15` | Client gone this long (s) => cancel its generation. *(advanced)* |

## Speed (drafter, caches)

| Key | Default | Meaning |
|---|---|---|
| `draft_models` | `{}` | Speculative decoding: {"<model>": "<drafter folder>"} (see tools/make_mtp_drafter.py). About 2x faster writing. |
| `drafter_mode` | `"on"` | on: a model with a drafter uses it (one request at a time). off: no drafter, max_concurrent at once. |
| `vlm_prefix_cache` | `1` | mlx-vlm prefix cache: reuse earlier turns of a conversation. *(advanced)* |

## Long conversations & replies

| Key | Default | Meaning |
|---|---|---|
| `auto_compact` | `1` | Shorten conversations that outgrow the context window instead of refusing them. |
| `compact_trigger_pct` | `85` | Compact once the prompt passes this % of the context. *(advanced)* |
| `compact_target_pct` | `55` | ...down to this % of the context. *(advanced)* |
| `compact_for_cache` | `1` | On mlx-vlm, compact already at the longest conversation the prefix cache can reuse (fast turns). *(advanced)* |
| `reply_budget_hint` | `1` | Tell the model how long its reply may be, so it doesn't run out mid-thought. |
| `thinking_budget_pct` | `75` | mlx-vlm: end the model's thinking after this % of max_tokens (0 = off). |
| `min_answer_tokens` | `1024` | ...always leaving at least this many tokens for the answer. *(advanced)* |

## Images

| Key | Default | Meaning |
|---|---|---|
| `vision_mode` | `1` | Serve image requests (switches the model to mlx-vlm). 0 = refuse them. |
| `vision_idle_seconds` | `300` | Idle time before switching back from mlx-vlm to mlx-lm. *(advanced)* |
| `vision_max_pixels` | `4194304` | Images are downscaled to at most this many pixels. *(advanced)* |
| `vision_thinking` | `1` | Thinking on by default for image requests (as on mlx-lm). *(advanced)* |

## Companion models

| Key | Default | Meaning |
|---|---|---|
| `companion_models` | `[]` | Small models kept loaded beside the main one (own ports), answering at once, e.g. a 0.5B for quick tasks. |
| `companion_base_port` | *(depends on the Mac)* | First companion port (default: upstream_port + 1). *(advanced)* |
| `companion_concurrency` | `4` | Parallel generations per companion. *(advanced)* |
| `companion_max_tokens` | `2048` | Default max_tokens for companions. *(advanced)* |
| `companion_cache_bytes` | `536870912` | Prompt-cache size per companion, in bytes. *(advanced)* |

## Reliability & watchdog

| Key | Default | Meaning |
|---|---|---|
| `load_timeout` | `900` | Max seconds for a model to load. *(advanced)* |
| `recovery_wait` | `900` | How long a request waits for the model to come back. *(advanced)* |
| `max_attempts` | `4` | Tries per request across model crashes. *(advanced)* |
| `stall_seconds` | `3600` | No output and no log activity this long => the model is hung and is restarted. *(advanced)* |
| `canary_interval` | `600` | Seconds between idle health checks (a tiny completion). *(advanced)* |
| `canary_timeout` | `180` | Timeout of that health check. *(advanced)* |
| `quick_crash_seconds` | `120` | A crash sooner than this after start counts as unstable. *(advanced)* |
| `backoff_cap` | `300` | Longest wait (s) between restarts after repeated crashes. *(advanced)* |
| `supervise_interval` | `3.0` | Watchdog tick in seconds. *(advanced)* |

## Paths & binaries

| Key | Default | Meaning |
|---|---|---|
| `upstream_port` | `8090` | Port of the model server this one supervises (this Mac only). Change it if another program needs 8090. *(advanced)* |
| `data_dir` | `"~/Library/Application Support/LocalLLMServer"` | Usage database, models.json, adaptive limits. *(advanced)* |
| `log_dir` | `"~/Library/Logs/LocalLLMServer"` | Model-server logs. *(advanced)* |
| `server_bin` | *(depends on the Mac)* | mlx_lm.server executable (default: found on PATH / ~/.local/bin). *(advanced)* |
| `vision_server_bin` | *(depends on the Mac)* | mlx_vlm.server executable. *(advanced)* |
| `mlx_python` | *(depends on the Mac)* | Python that has mlx installed (default: from server_bin's shebang). *(advanced)* |
| `downloader` | *(depends on the Mac)* | Command used for model downloads (tests only). *(advanced)* |
