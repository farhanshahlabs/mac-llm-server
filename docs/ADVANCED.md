# Advanced topics

Deep dives behind the features in the README. Numbers were measured on a MacBook Pro M5 Pro (64 GB) unless noted.

## Faster writing with the model's own drafter (MTP)

```bash
~/.local/share/uv/tools/mlx-vlm/bin/python tools/make_mtp_drafter.py \
    --source Qwen/Qwen3.8-27B --for-model mlx-community/Qwen3.8-27B-8bit
launchctl kickstart -k gui/$(id -u)/com.localllm.server
```

`--source` is the original (non-MLX) model; `--for-model` the MLX model you serve (any quantization of the same
model works). The dashboard then shows *fast mode*. To turn it off, remove the model from `draft_models` in
`config.json` and restart. Check the gain on your Mac: on a smaller GPU the drafter's extra work can matter more.

**Reasoning levels.** Qwen3.8's template accepts only `low`, `medium` and `xhigh` and fails the request on
anything else (e.g. OpenCode's `high`). The server reads which levels each model's template accepts, maps the
request onto the nearest one (`high` → `xhigh`, `minimal` → `low`, `none` → thinking off), says so in an
`X-LocalLLM-Note` header, and lists the levels as `reasoning_efforts` in `/v1/models` and `/admin/info`.

So that apps can show a level picker, each model in `/v1/models` (and `GET /v1/models/{id}`) also has:

```json
"reasoning": {"supported_efforts": ["xhigh", "high", "low", "none"], "default_effort": "high",
              "default_enabled": true, "mandatory": false},
"supported_parameters": ["reasoning", "reasoning_effort", "include_reasoning", "max_tokens", "..."],
"capabilities": ["completion", "vision", "thinking"]
```

`none` means thinking off. A model with only an on/off switch lists `["high", "none"]`. Send the level as
`reasoning_effort`, `reasoning: {"effort": ...}` or `chat_template_kwargs.reasoning_effort`. A level also turns
thinking on, even if the request says `enable_thinking: false`.

Nothing here is set per model: the levels are read from the chat template of whatever model is installed (a new
download or a changed template is read again on the next request). A template that uses `reasoning_effort` without a
fixed list (gpt-oss) is shown as `high`, `medium`, `low`; a template with only `enable_thinking` as on / off. The
dashboard's "Recent requests" shows the level each request ran with.

**One fast reply, or several at once.** The drafter doubles the speed of *one* reply, but speculative decoding
doesn't batch, so such a model serves one request at a time and everyone else waits (in this server's line, or
in LocalLLMProxy's). Without the drafter the same model serves `max_concurrent` (2) requests side by side, each
at roughly the plain speed: a short request no longer waits behind a long one. Both run on mlx_vlm with the same
prefix cache.

- `"drafter_mode": "off"` in `config.json`: always parallel. Default `on`.
- Switch while running: `curl -X POST localhost:8080/admin/serving_mode -d '{"mode":"parallel"}'` (or
  `"single"`). The model reloads (~20-40 s) as soon as no request is running; requests meanwhile wait, none is
  cut off. `/admin/info` shows `serving_mode` and `single_stream`; LocalLLMProxy follows it by itself (1 or 2
  requests at a time). A runtime switch lasts until the next restart; `drafter_mode` sets the starting mode.
- Which is better for your traffic: `/usr/bin/python3 tools/bench_serving.py --out bench.json` (while nothing else
  uses the model, ~20 min) runs agent-like scenarios in both modes and recommends `single`, `parallel` or `auto`.

## Long conversations (agents, overnight jobs)

**How much context you get.** On mlx-vlm (fast mode, images) the prefix cache admits a prompt only if *twice*
its KV cache fits next to the model, so the limit is lower than the raw memory suggests. Measured on a 64 GB
M5 Pro (GPU limit 55.7 GB), Qwen3.8-27B with the MTP drafter:

| Setup | Context |
|---|---|
| 8-bit weights | ~155k tokens |
| 8-bit weights + `"kv_bits": 8` | 256k (the model's maximum) |
| 4-bit weights | 256k |
| 8-bit weights + `sudo sysctl iogpu.wired_limit_mb=61440` (resets at reboot) | ~220k |

The limit is shown on the dashboard, in `/admin/info` and in `/v1/models` (`context_length`, `max_model_len`).
Expect long contexts to be slow: ~250 tokens/s reading (256k from scratch ≈ 17 minutes) and a few tokens/s writing.

**Fast turns need the conversation to be reused.** Agents resend the whole conversation every turn; when the
prefix cache has it, a turn starts in seconds, otherwise the whole conversation is read again (minutes). On
hybrid models such as Qwen3.8 the cache restores a full snapshot, which needs about 5x the conversation's KV
cache in free memory, so reuse stops well before the context limit. Measured on the 64 GB M5 Pro, 8-bit
Qwen3.8-27B: every turn reused at 50k and 62k tokens (7–17 s), only once at 70k, never at 95k (6 minutes per
turn). The server computes this **reuse limit** (`reuse_context_tokens` in `/admin/status`; ~61k here, ~100k
with 4-bit weights) and, with `compact_for_cache` (on by default), compacts once a conversation passes it, so
every turn stays fast. A single big message (a long document) is never shortened for this; only the real
context limit applies to it. Free RAM counts too: apps left open overnight lower the reuse limit.

**When a conversation gets too long** (`auto_compact`, on by default): once the prompt passes the reuse limit
(or 85% of the context without `compact_for_cache`), the server keeps the system prompt, the first user message and the most recent messages word for
word, and replaces the oldest part with one note listing what was removed (the user's later instructions,
the tools called, the start of each reply). The cut is remembered, so the next turns start the same way and
the prefix cache still reuses them. The reply carries an `X-Context-Compacted` header and the dashboard
shows an event. With `auto_compact` off, the client gets OpenAI's `context_length_exceeded` error ("This
model's maximum context length is N tokens…"), which agent frameworks treat as "compact and retry".

If the model server refuses a prompt for lack of memory anyway (other apps using RAM), the server lowers the
limit until the next restart, compacts and retries on the same stream; the client never sees the refusal.

## Replies that run out of room ("response truncated")

A thinking model can spend a reply's whole `max_tokens` deliberating (e.g. working out arithmetic by hand)
and stop before writing an answer; clients then report the reply as truncated. Two nudges keep it inside the limit:

- **A note to the model** (`reply_budget_hint`, on): the end of the system message says how long a reply may
  be, thinking included, and to keep reasoning short, use a tool or script for long calculations, and split
  work that won't fit. The number is the client's `max_tokens` rounded down to 1024, so the system message stays
  the same from turn to turn (the prefix cache keeps working). Requests asking for under 1024 tokens are left alone.
- **A thinking budget** (mlx-vlm only; `thinking_budget_pct`, 75): after 75% of `max_tokens` (always leaving
  `min_answer_tokens`, 1024, for the answer) mlx-vlm ends the thinking with `</think>` and the model answers.
  A client's own `thinking_budget` wins. mlx_lm.server has no such option, so there only the note applies.

A reply that still reaches `max_tokens` is logged ("reply reached max_tokens and was cut off").

## Lid closed / overnight

The server keeps the Mac from idle-sleeping while it works, but macOS still sleeps when the lid closes
(unless an external display and power are connected). To keep serving with the lid closed:

```bash
sudo pmset -a disablesleep 1      # undo with: sudo pmset -a disablesleep 0
```


## Translation models

**Translation models** (TranslateGemma, recognised by its chat template): apps send an ordinary chat message and
  `translation.py` rewrites it into the exact prompt the model was trained on. Languages come from `source_lang` /
  `target_lang` in the request, an instruction such as "Translate to Urdu: …" / "Käännä englanniksi: …", or are
  detected (Finnish, English, Arabic, Urdu, Swedish, …); otherwise it translates between `translate_default_pair`
  (`"en,fi"`). Replies carry `X-Translate-Source` / `X-Translate-Target`. Works as the main model or as a companion.
