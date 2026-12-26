# Changelog

## 1.4.1 (2026-12)

- **Thinking levels for apps.** `/v1/models` now lists each model's thinking levels in the field names apps read:
  `reasoning` (`supported_efforts`, `default_effort`, like OpenRouter), `supported_parameters` and `capabilities`
  (`thinking`, `vision`, like Ollama / LM Studio), next to the existing `reasoning_efforts`. "Thinking off" is listed
  as `none`. Models with only an on/off switch list `high` and `none`. New: `GET /v1/models/{id}`.
- **A level always turns thinking on.** `reasoning_effort: low` together with `enable_thinking: false` made Qwen4's
  template fail (an empty reply). The level now wins.
- **Chat page:** the Thinking checkbox is now a level picker with the levels of the selected model.
- **Dashboard:** "Recent requests" shows the thinking level each request ran with (grey = the model's default,
  because the request named none).
- Levels always come from the installed model's own chat template, so another model brings its own levels without
  any setting. A new download or template change is picked up without a restart. Templates that take any level
  without listing them (gpt-oss) are offered high / medium / low.

## 1.4.0 (2026-12)

- **Performance modes** on the dashboard: Max, Balanced (~60% speed), Power save (background priority, ~40%) and
  Auto (Max while you are away from the Mac, Balanced while you use it). **"Give me my Mac back for N minutes"**
  throttles the model (~18% speed, new requests held up to 5 minutes) and then returns to the chosen mode. Requests
  are never refused because of a mode: they wait in line. `/admin/info` reports the mode so a router can prefer
  another machine.
- **Long contexts get smaller prompt chunks** (prefill step), so a 230k-token prompt no longer runs the GPU out of
  memory (measured on Qwen4-35B-A3B 6-bit).
- **Failed starts** only lower the memory limits when the failure was really about memory; a setting the model
  doesn't support is reported as an error instead of shrinking every limit.

- **Updates from the dashboard, with automatic rollback:**
  - **Server version:** update this server from GitHub (`server_update_repo`) or from an uploaded .zip. Files are
    backed up first and `config.json` is kept; a guard process restores the backup if the new version isn't healthy.
  - **Runtime:** `mlx-lm` / `mlx-vlm` updates (`runtime_updates`: off / notify / auto, daily at
    `runtime_update_hour`). Installed side by side, checked with the loaded model, switched back on failure.
    "Install now" when they are missing.
- **Uninstall from the dashboard**, from `Uninstall LLM Server.command`, or `uninstall.sh --purge|--all`. You choose
  what goes (service, history, logs, models, tools, program folder); it never deletes outside those folders.
- **Easier install:** `Install LLM Server.command` (double-click). The installer installs the Command Line Tools
  and uv when missing, picks the profile from the Mac's memory, asks before downloading the model, and opens the
  dashboard. [INSTALL.md](INSTALL.md) explains it step by step.
- **Models mlx-lm can't load** (e.g. Qwen4 `qwen4_moe` on mlx-lm 0.32) always run on mlx-vlm, also for text.
- **GPU out of memory on a long prompt** (Metal `kIOGPUCommandBufferCallbackErrorOutOfMemory`): the model server is
  restarted, the context limit is lowered (kept until the server restarts), and the conversation is compacted and
  retried. Without auto-compaction the client gets `context_length_exceeded`, so agent tools compact on their own.

## 1.3.0 (2026-12)

First public release.

- **Customization:**
  - Presets (named model + defaults, listed in `/v1/models`).
  - A Settings card listing every setting with its source; it can edit `config.json` and restart.
  - `settings_registry.py` and `docs/CONFIGURATION.md` document every setting.
  - Hardware profiles (`install.sh --profile 16gb|32gb|64gb|team-server`).
  - Ports can be changed on the Settings card. Invalid, duplicate or busy ports are refused before saving, and
    the dashboard follows the server to its new port after the restart.
- **Models:**
  - Search Hugging Face from the dashboard (name, author, type, min/max size, sort), with fit-for-this-Mac badges.
  - Download several models at once.
  - A recommended starter list.
- **Teams:**
  - Optional API keys with labels and per-key requests-per-minute limits.
  - Usage per key label.
  - A "Connect an app" card with snippets (curl, OpenAI SDK, OpenCode, Continue).
- **Dashboard:** callers behind a router are shown by the client tag it sends (`X-Client`), with where the request
  came from: `jira-bot via 192.168.1.9`.
- **Dashboard:** an "All time" range for lifetime stats. Requests are kept forever; health samples are kept 35 days.
- **Chat:**
  - Markdown with code copy buttons.
  - Saved and searchable conversations, export, system prompt, presets, regenerate and edit.
  - Context meter.
- **Operations** (from a month of logs, see `docs/OPERATIONS.md`):
  - Runtime log rotation with several copies kept.
  - Far fewer log lines.
  - No wasted idle-cache restarts on mlx-vlm.
  - Offline model loads.
  - Silent client disconnects.
  - A more tolerant daily reload.

## 1.2.0 (2026-11)

- Reasoning levels mapped onto what each model's template accepts.
- Single and parallel serving modes, switchable at runtime.

## 1.1.0 (2026-11)

- Translation models (TranslateGemma).
- Companion models.
- `eager_switch_models` and `return_to_default_seconds`.
