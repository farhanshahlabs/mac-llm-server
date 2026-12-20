# Running it day to day

What a month of 24/7 use on a MacBook Pro M5 Pro (64 GB, Qwen3.8-27B 8-bit + MTP drafter) showed, and what
changed because of it. Use it to read your own dashboard.

## The numbers

| | Measured |
|---|---|
| Requests | ~38,000 in 32 days (peaks of 4,000/day from one automated client) |
| Outcome | 99.1% served; 0.5% client hung up; 0.2% rejected as busy; 0.2% errors (none in the last 3 weeks) |
| Out-of-memory crashes | 0 (peak memory 50.6 of 51.8 GiB allowed) |
| Writing speed | 13.5 / 17.6 / 21.1 tok/s (p10 / median / p90) |
| Reading speed (uncached) | ~380–460 tok/s |
| Time to first token | median 7 s, p90 93 s (long agent prompts that missed the cache) |

## What to watch

- **Busy time** (dashboard chart). With the drafter on, the model serves one request at a time. Once busy time
  approaches 90%+, callers queue for minutes. In our case one automated client sent 94% of all requests. The fix is
  to give each client an API key and a rate limit (`api_keys` with `rpm`), switch to parallel serving
  (`drafter_mode: "off"`), or move batch work to off-hours.
- **First-token time vs. prompt size.** Long prompts (40k+ tokens) are fast only when the prompt cache reuses the
  previous turn. Images and conversations whose start changes every turn never hit the cache, so each such
  request reads the whole prompt again (~100 s for 40k tokens).
- **Compaction events.** If almost every turn is compacted, the client is resending a history far larger than the
  context window. Let the client compact (it sees `context_length` in `/v1/models`), or raise the context with
  `kv_bits: 8`.
- **Replies cut at `max_tokens`.** These are logged. Real truncations were ~0.35%, mostly clients asking for too few tokens.

## What changed after reviewing the logs (version 1.3.0)

| Problem | Fix |
|---|---|
| Model-server log rotated only at startup (one copy grew to 160 MB) | Rotated while running past `log_max_mb` (20 MB), keeping `log_keep` (3) copies. Companion logs too. |
| ~70% of log bytes were "decode progress" lines | mlx-vlm progress every `vlm_log_progress_interval` (200) tokens instead of 10. |
| Cache-stats poll wrote a log line every 10 s, even when idle | Every 10 s while busy, every 60 s when idle. |
| 75% of "idle: release prompt cache" restarts freed < 2 GiB and threw away a warm cache | Only on mlx-lm. mlx-vlm's cache has its own budget and evicts by itself. |
| Every model load asked Hugging Face for updates | `HF_HUB_OFFLINE=1` for the model server when the model is fully downloaded (`hf_offline`). |
| Tracebacks in the server log when a client hung up | Disconnects are silent. |
| One client could saturate the model | Optional API keys with per-key `rpm` limits, and usage per key label. |
| Daily reload could be missed if the Mac was busy or asleep at that minute | 5-minute window. |

## Health checks

- `GET /admin/health` returns 200 when the model is ready, or 503 otherwise.
- `GET /admin/status` returns the state, the model, the queue, memory and the last event.
- The **Incidents & events** card lists restarts, memory crashes, limit changes, compactions and settings changes.
