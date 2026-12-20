# Contributing

Thanks for helping. Keep the server **standard library only**: it runs with the macOS system Python
(`/usr/bin/python3`, 3.9+). Only the model servers (`mlx-lm`, `mlx-vlm`) have dependencies, and they live in their
own uv environments.

## Layout

| File | What it does |
|---|---|
| `server.py` | HTTP server, model supervisor, request admission, routing, admin API |
| `settings_registry.py` | Every setting: default, type, group, doc (drives the Settings card and docs) |
| `presets.py` | Presets: named model + request defaults |
| `mlx_profile.py` | Memory-aware limits from the Mac's hardware and the model; crash-adaptive state |
| `compaction.py`, `reply_budget.py`, `reasoning.py`, `translation.py` | Request rewrites |
| `model_catalog.py` | Downloaded models, default, enable/disable, downloads, Hugging Face search |
| `usage_store.py` | SQLite usage, events, health samples for the dashboard |
| `dashboard.html`, `chat.html` | Single-file pages, vanilla JS, no CDN (must work offline) |
| `tests/` | Unit tests and end-to-end tests against fake model servers |
| `tools/` | Benchmarks, MTP drafter extraction, docs generator |

## Workflow

1. Run the tests: `/usr/bin/python3 -m unittest discover -s tests -v` (about 5 minutes, no GPU needed).
2. When you add a setting, read it with `_env("NAME", default)` in `server.py`, add it to `settings_registry.py`
   with the same default, and run `/usr/bin/python3 tools/gen_config_docs.py`. A test fails if they drift apart.
3. Preview UI changes without touching a running service. Start a second server on other ports with a fake model:

   ```bash
   LLM_SERVER_SERVER_BIN=$PWD/tests/fake_mlx_server.py LLM_SERVER_COMPANION_MODELS="" \
   LLM_SERVER_LISTEN_PORT=18080 LLM_SERVER_UPSTREAM_PORT=18090 LLM_SERVER_DEFAULT_MODEL=fake/model \
   LLM_SERVER_REQUIRE_DOWNLOADED=0 LLM_SERVER_DATA_DIR=/tmp/llm-dev/data LLM_SERVER_LOG_DIR=/tmp/llm-dev/logs \
   LLM_SERVER_CONFIG=/tmp/llm-dev/config.json FAKE_STATE_DIR=/tmp/llm-dev LLM_SERVER_KEEP_AWAKE=0 \
   /usr/bin/python3 server.py
   ```

   The pages are read from disk on every request, so reload the browser after editing them.
   **Never** reuse the live ports (8080/8090/8091+). On startup the server stops whatever model server holds its
   upstream port.
4. Model output is untrusted. Pages must insert it as text (or escaped), never as raw HTML.

## Reporting issues

Include:
- your Mac (chip, RAM) and macOS version;
- the model;
- `mlx-lm` / `mlx-vlm` versions (`uv tool list`);
- the relevant lines from `~/Library/Logs/LocalLLMServer/`.
