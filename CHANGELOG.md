# Changelog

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
