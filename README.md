# LocalLLMServer

Run open-weight LLMs on your Apple Silicon Mac with an **OpenAI-compatible API**, a **chat page** and a
**dashboard**. Any app that talks to OpenAI can use it: scripts, coding agents and editor plugins.
It is built for unattended use, such as overnight jobs and agents: slow is fine, crashing is not.

- **Pure Python standard library.** There is nothing to `pip install` for the server itself. Models run on
  Apple's [MLX](https://github.com/ml-explore/mlx) through `mlx-lm` / `mlx-vlm`, which the server starts and supervises.
- **One command to install.** It starts at login as a launchd service and restarts itself if anything dies.
- **Tuned to your Mac's memory.** Context length, caches and concurrency are computed from your RAM and the model.

![Dashboard](docs/images/dashboard.jpg)

## Tested hardware

| Mac | Memory | Model | Notes |
|---|---|---|---|
| MacBook Pro, **M5 Pro** | **64 GB** | Qwen3.8-27B **8-bit** + MTP drafter, plus a 0.5B companion | Daily driver for weeks of 24/7 use: ~38k requests in a month with no out-of-memory crash. 16–22 tok/s writing, ~400 tok/s reading, up to ~150k-token context. |
| MacBook Pro, **M1 Pro** | **32 GB** | Qwen3.8-27B **4-bit** | Second machine on the same network. |

Other Apple Silicon Macs (M1–M5, 16 GB and up) should work, because limits are computed from the hardware,
but they haven't been tested. A rough guide for the weights is that they may use up to ~85% of the GPU memory
limit, which is about 75% of RAM:

| RAM | Comfortable model size | Starter config |
|---|---|---|
| 16 GB | 4–8B at 4-bit (e.g. Qwen3-8B 4-bit) | `examples/config-16gb.json` *(untested estimate)* |
| 32 GB | up to ~27B at 4-bit, or a 30B MoE | `examples/config-32gb.json` *(tested, M1 Pro)* |
| 64 GB | 27B at 8-bit, ~35B MoE | `examples/config-64gb.json` *(tested, M5 Pro)* |

## Features

- **OpenAI-compatible API** at `http://<mac>:8080/v1` (`/chat/completions`, `/completions`, `/models`),
  with streaming, images, reasoning levels and real context lengths in `/v1/models`, which agents use to auto-compact.
- **Chat page**:
  - Markdown, code blocks with copy buttons, and thinking shown separately.
  - Images: attach, paste or drop.
  - Saved conversations, a system prompt, presets, regenerate and edit.
  - Export to JSON or Markdown.
  - Per-reply speed and context meters.
- **Dashboard**:
  - Status, memory, requests, speeds, cache reuse, incidents and usage per caller, over 24 hours, 7 days,
    30 days or **all time** (lifetime totals since the first request).
  - Search Hugging Face and download models, see what's recommended for your Mac, connect an app, and change settings.
- **Customizable**:
  - **Presets**: a named model plus defaults, used like a model name.
  - **Settings page** with every knob.
  - **API keys** with per-key rate limits.
  - **Hardware profiles.**
- **Keeps itself healthy**:
  - Restarts the model if it crashes or hangs, and retries the request transparently.
  - Shrinks memory limits after an out-of-memory crash and recovers them after stable days.
  - Keeps the Mac awake while it works.
  - Rotates its logs.
- **Long conversations**:
  - Compacts conversations that outgrow the context instead of failing.
  - Keeps the prompt cache reusable, so agent turns start in seconds.
  - Nudges thinking models to finish inside `max_tokens`.
- **About 2× faster writing** on Qwen3.5/3.6/3.8, using the model's own Multi-Token-Prediction head as a drafter
  (see [docs/ADVANCED.md](docs/ADVANCED.md)).
- **Companion models**: tiny models kept loaded next to the main one that answer instantly. **Translation models**
  (TranslateGemma) work from plain chat messages.

## Quick start

**Not a developer?** Follow [INSTALL.md](INSTALL.md): download the .zip, double-click **Install LLM Server.command**.

Requirements: an Apple Silicon Mac on macOS 14+. The installer adds what is missing (the Xcode Command Line Tools
and [uv](https://docs.astral.sh/uv/), after asking).

```bash
git clone https://github.com/farhanshahlabs/mac-llm-server ~/local-llm-server
cd ~/local-llm-server
./install.sh                         # settings picked from this Mac's memory; or --profile 16gb|32gb|64gb
```

The installer:
1. Checks the Mac; installs the Command Line Tools and uv if they are missing.
2. Installs `mlx-lm` and `mlx-vlm` in their own environments.
3. Creates `config.json` (from the profile that fits this Mac's memory).
4. Downloads the default model (asks first; `--yes` doesn't ask).
5. Runs the test suite against fake models (~5 minutes; `--skip-tests` skips it).
6. Starts the launchd service `com.localllm.server`, waits until the model answers and opens the dashboard.

Re-run it any time to update or change options:
- `--model mlx-community/...` sets the default model.
- `--name` sets the name shown on the dashboard.
- `--port 8081` changes the port.
- `--no-download` skips the model download.
- `MLX_LM_VERSION=… MLX_VLM_VERSION=…` pins the MLX versions.

Then open:

| What | Where |
|---|---|
| Chat | <http://localhost:8080/> |
| Dashboard | <http://localhost:8080/dashboard> |
| API base URL | `http://localhost:8080/v1`, or `http://<mac-name>.local:8080/v1` from other machines |

```bash
curl -s http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi in 3 words"}],"max_tokens":200}'
```

## Finding and downloading models

On the dashboard's **Models** card:

- **Recommended for this Mac** lists a short starter list, each marked *fits*, *tight* or *too big* for your memory.
- **Find models on Hugging Face** searches every MLX model on the Hub by name and author. You can filter by
  type (text or vision) and size (min/max GB), and sort by downloads, trending, likes or recency.
  - Each result shows its size, quantization, whether it fits your Mac and whether you already have it.
  - Tick several and choose **Download selected**.
  - Downloads run in the background and are refused up front if a model won't fit in memory or on disk.
- Downloaded models can be made the default, loaded, disabled or deleted from the same table.
- Requests for a model that isn't fully downloaded are refused, so there are no surprise 30 GB downloads.

The same search is available as an API: `GET /admin/hf/search?q=qwen3&max_gb=20&kind=vision&sort=downloads`.

## Connecting apps

The dashboard's **Connect an app** card gives you copy-paste snippets filled in with your Mac's address, model
names and context length. It covers curl, the OpenAI SDK (Python and JavaScript), OpenCode, Continue, and any
other OpenAI-compatible app. In short:

- **Base URL:** `http://<mac-name>.local:8080/v1`
- **API key:** anything (e.g. `local`), unless you set `api_keys` (see below).
- **Model:** a model id, an alias, a preset name, or `default`.

To let other machines connect, set `listen_host` to `0.0.0.0` (Settings, or `config.json`).

## Customizing it

Every setting is documented in [docs/CONFIGURATION.md](docs/CONFIGURATION.md) and shown on the dashboard's
**Settings** card. That card shows each setting's current value and where it came from (default, `config.json` or
an environment variable). It can edit `config.json` and restart the server to apply the change, but only from the
Mac itself.

The order of precedence is: environment variable `LLM_SERVER_<KEY>` > `config.json` > built-in default.

### Presets: your own "models"

A preset is a model plus default settings, used like a model name. It's similar to an Ollama Modelfile or an
LM Studio preset, but any OpenAI client can choose one just by picking it from `/v1/models`.

```json
"presets": {
  "coder":  {"model": "mlx-community/Qwen3.8-27B-4bit", "temperature": 0.2, "thinking": false,
             "system_prompt": "You are a senior engineer. Answer with working code first.",
             "description": "Focused coding help"},
  "deep":   {"thinking": true, "max_tokens": 16384, "description": "Harder questions"},
  "quick":  {"model": "mlx-community/Qwen2.5-0.5B-Instruct-4bit", "max_tokens": 512}
}
```

- **Keys:**
  - `model`: leave it out to use the default model.
  - Sampling: `system_prompt`, `temperature`, `top_p`, `top_k`, `min_p`, `max_tokens`, `repetition_penalty`,
    `presence_penalty`, `frequency_penalty`, `seed`, `stop`.
  - Thinking: `thinking` (true/false) and `reasoning_effort`.
  - `description` is shown in pickers.
- **Precedence:** the request's own values always win. A preset only fills in what the client didn't send.
- **System prompt:**
  - It's added as the first message.
  - If the conversation already has a system message, the preset's text is put in front of it.
- **Discovery:** presets show up in `/v1/models` with `"owned_by": "preset"`, and in the chat page's model
  picker.
- **Response:** each reply carries an `X-LocalLLM-Preset` header.

### Sharing one Mac with a team: API keys

The server is open by default, which is fine on your own machine or a trusted network. To share it, add keys:

```json
"listen_host": "0.0.0.0",
"api_keys": {
  "a-long-random-key-for-alice": "alice",
  "another-key-for-the-nightly-agent": {"label": "nightly-agent", "rpm": 30}
}
```

- Generate keys with `openssl rand -hex 24`. A full example is in `examples/config-team-server.json`.
- **What needs a key:** `/v1/*` and every admin change need `Authorization: Bearer <key>`. Read-only pages and
  status stay open.
- **In the browser:** the chat page and dashboard ask for a key once and remember it.
- **Usage:** the dashboard shows usage per key **label** instead of per IP address. Behind a router such as
  LocalLLMProxy, the client tag it passes on in `X-Client` is shown too: `jira-bot via 192.168.1.9` (a label for
  statistics only; access and limits still go by the API key).
- **Rate limits:** `rpm` limits a key to that many requests per minute. Automation that floods the model gets a
  `429` with `Retry-After`, while everyone else is unaffected.
- **Safety:** keys are never shown on the Settings page; edit them in `config.json`. Deleting model files and
  changing settings are only allowed from the Mac itself.

### Other common tweaks

| Want to… | Setting |
|---|---|
| Serve other machines | `listen_host: "0.0.0.0"` |
| Use another port | `listen_port` (and `upstream_port` if 8090 is taken). On the Settings card, busy ports are refused and the page follows the server to the new port. |
| Short names for models | `model_aliases: {"qwen": "mlx-community/Qwen3-8B-4bit"}` |
| More context on a smaller Mac | `kv_bits: 8` (about twice the context, tiny quality cost) |
| Cap memory used by the model | `max_gpu_gib: 20` |
| Several users at once vs. fastest single reply | `max_concurrent`, `drafter_mode` (see [ADVANCED](docs/ADVANCED.md)) |
| Instant answers for quick tasks | `companion_models: ["mlx-community/Qwen2.5-0.5B-Instruct-4bit"]` |
| Go back to the default model after using another | `return_to_default_seconds: 600` |
| Refuse image requests | `vision_mode: 0` |

## Files and logs

| What | Where |
|---|---|
| Config | `config.json` next to `server.py` (not in git) |
| Usage history (kept forever; health samples 35 days), model choices, adaptive limits | `~/Library/Application Support/LocalLLMServer` |
| Logs (rotated at 20 MB, 3 kept) | `~/Library/Logs/LocalLLMServer` |
| Models | `~/.cache/huggingface/hub` |

## Troubleshooting

- **The dashboard says "not downloaded".** Download the model from the Models card. The server never downloads
  models implicitly.
- **A request gets `429 server busy`.** The model is already serving as many requests as memory allows. Retry
  after `Retry-After` seconds, or lower `max_concurrent` if you want a strict queue instead (`reject_when_busy: 0`).
- **`context_length_exceeded`.** The prompt doesn't fit even after compaction. Use a smaller prompt, set `kv_bits: 8`,
  or use a 4-bit model.
- **Port 8080 is in use.** Run `./install.sh --port 8081`.
- **Restart the service:** `launchctl kickstart -k gui/$(id -u)/com.localllm.server`
- **Lid closed.** macOS sleeps when the lid closes. See [ADVANCED](docs/ADVANCED.md#lid-closed--overnight).
- **Logs:** `tail -f ~/Library/Logs/LocalLLMServer/mlxserver-child.log`

## Security

- **Default:** the server listens on `127.0.0.1` (this Mac only) and has no authentication.
- **Opening it up:** if you set `listen_host: "0.0.0.0"`, anyone on the network can use the models and change
  what's loaded. Add `api_keys` before you open it beyond a trusted network.
- **Protected either way:** changing settings and deleting model files are allowed from the Mac itself only,
  even with keys.
- **No TLS:** use an SSH tunnel or a reverse proxy if you need encryption. A reverse proxy running *on the same
  Mac* makes every caller look local, so it can change settings. Require `api_keys` in that setup.
- **Internet:** the dashboard's charts load Chart.js from jsDelivr. Everything else works offline.

## More

- [docs/ADVANCED.md](docs/ADVANCED.md) covers the speculative decoding drafter, single vs. parallel serving, long
  conversations and the prompt cache, thinking budgets, translation models, and the lid-closed setup.
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md) is the full settings reference.
- [docs/OPERATIONS.md](docs/OPERATIONS.md) covers what a month of 24/7 use taught us, and how to read the dashboard.
- **Several Macs:** run one server per Mac. A small router (LocalLLMProxy, a separate project) can spread
  requests and fail over between them using `/admin/info`.
- **Admin API:** `GET /admin/status|health|info|models|settings|connect|recommended|hf/search`, and
  `POST /admin/load|stop|restart|serving_mode|settings|restart_server` plus
  `/admin/models/{download,default,enable,disable,delete}` with `{"model": "<id>"}`.

## Development

```bash
/usr/bin/python3 -m unittest discover -s tests -v     # ~5 minutes, no GPU needed
/usr/bin/python3 tools/gen_config_docs.py             # after adding a setting to settings_registry.py
```

The end-to-end tests run the real server against fake `mlx_lm.server` / `mlx_vlm.server` processes. They cover
crashes, hangs, out-of-memory recovery, streaming, queueing, image switching, downloads, presets, API keys and
log rotation. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Performance modes

The dashboard's **Performance** card: **Max** (everything), **Balanced** (the model pauses part of every second:
~60% speed, one request at a time), **Power save** (macOS background priority, your own apps always go first: ~40%)
and **Auto** (Max while you are away from the Mac, Balanced while you use it). **Give me my Mac back for N minutes**
throttles it (~18% speed; new requests wait up to `throttle_hold_seconds`, 5 minutes) and then goes back to the chosen
mode. Requests are never refused because of a mode. Speeds measured on an M5 Pro with Qwen4-35B-A3B 6-bit (51 tok/s
at Max). From a script: `curl -X POST localhost:8080/admin/performance -d '{"throttle_minutes": 30}'`.

## Updates

Both are one click on the dashboard, and both undo themselves if the new version doesn't work:

- **Server version** (this project): from GitHub (setting `server_update_repo`, `"owner/name"`) or from a .zip you
  choose. The current files are backed up to `~/Library/Application Support/LocalLLMServer/server-backups`, the new
  ones are checked (every `.py` must compile) and copied in (`config.json` is kept), and the server restarts. A guard
  process started from the backup copies it back if the new version isn't healthy in time, even if it can't start.
- **Runtime** (`mlx-lm`, `mlx-vlm`): checked daily at `runtime_update_hour`. `runtime_updates`: `off`, `notify`
  (default: one-click "Update now") or `auto`. A new version is installed next to the current one
  (`.../LocalLLMServer/runtimes/<package>-<version>`), the server switches to it and checks that the model loads and
  answers; if not, it switches back. A version that failed is not tried again automatically.

## Uninstall

On the dashboard (**Uninstall**, type `UNINSTALL`), by double-clicking **Uninstall LLM Server.command**, or:

```bash
./uninstall.sh            # stops and removes the service; keeps models, history, logs and this folder
./uninstall.sh --purge    # also deletes usage history, logs and installed runtime versions
./uninstall.sh --all      # also deletes downloaded models, the mlx-lm / mlx-vlm tools and this folder
```

## License

[GPL-3.0](LICENSE). You may use, study, change and share this software. If you distribute a modified version,
it must stay open source under the same license.
