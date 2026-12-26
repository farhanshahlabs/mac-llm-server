"""SQLite storage + statistics for the proxy dashboard. Standard library only, Python 3.9 compatible.

Tables
  requests  one row per completion request (outcome, tokens, latency, queue wait, retries, ...)
  events    incidents and lifecycle: restarts, out-of-memory crashes, limit changes, loads, ...
  samples   periodic health samples: state, model-process memory (incl. GPU), prompt cache, queue
"""

import sqlite3
import threading
import time

RANGES = {"1h": (3600, 120), "24h": (24 * 3600, 3600), "7d": (7 * 86400, 6 * 3600), "30d": (30 * 86400, 86400)}  # (span, bucket) seconds
# "all": everything since the first request. Requests are never pruned; buckets grow with the history.
ALL_TIME = "all"
PROMPT_BUCKETS = [("< 1k", 0, 1000), ("1-4k", 1000, 4000), ("4-16k", 4000, 16000),
                  ("16-32k", 16000, 32000), ("32k+", 32000, 10 ** 12)]
SAMPLE_RETENTION_DAYS = 35
EVENT_RETENTION_DAYS = 365

_REQUEST_COLUMNS = {  # added after the first release; migrated in place
    "queue_ms": "INTEGER DEFAULT 0",
    "status": "TEXT DEFAULT 'ok'",
    "attempts": "INTEGER DEFAULT 1",
    "stream": "INTEGER DEFAULT 0",
    "estimated": "INTEGER DEFAULT 0",
    "ttft_ms": "INTEGER",          # streams: request sent -> first generated token (prompt reading)
    "gen_ms": "INTEGER",           # streams: first token -> last token (writing)
    "cached_tokens": "INTEGER",    # prompt tokens served from the server's prompt cache
    "images": "INTEGER DEFAULT 0",
    "backend": "TEXT",             # lm (mlx_lm.server) | vlm (mlx_vlm.server) | remote
    "client": "TEXT",              # IP address of the caller
    "thinking": "TEXT",            # thinking level the request ran with: low / off / high (default) ...
}
_COLS = ("ts, model, prompt_tokens, completion_tokens, latency_ms, COALESCE(queue_ms,0) queue_ms,"
         " COALESCE(status,'ok') status, COALESCE(attempts,1) attempts, COALESCE(stream,0) stream,"
         " COALESCE(estimated,0) estimated, ttft_ms, gen_ms, cached_tokens, COALESCE(images,0) images, backend, client, thinking")


def percentile(values, p):
    """Linear-interpolated percentile (p in 0..100); None for an empty list."""
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def _r(x, n=1):
    return None if x is None else round(x, n)


def _speeds(r):
    """(prefill tok/s, decode tok/s) of one row; None where it can't be measured (non-streamed)."""
    prefill = decode = None
    if r["ttft_ms"] and r["prompt_tokens"]:
        prefill = max(r["prompt_tokens"] - (r["cached_tokens"] or 0), 1) / (r["ttft_ms"] / 1000.0)
    if r["gen_ms"] and (r["completion_tokens"] or 0) > 1:
        decode = (r["completion_tokens"] - 1) / (r["gen_ms"] / 1000.0)
    return prefill, decode


class UsageStore:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()

    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def init(self):
        with self.lock:
            conn = self._conn()
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("""CREATE TABLE IF NOT EXISTS requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, model TEXT,
                    prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER, latency_ms INTEGER)""")
                have = {r["name"] for r in conn.execute("PRAGMA table_info(requests)")}
                for col, decl in _REQUEST_COLUMNS.items():
                    if col not in have:
                        conn.execute(f"ALTER TABLE requests ADD COLUMN {col} {decl}")
                conn.execute("""CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, kind TEXT NOT NULL, text TEXT)""")
                conn.execute("""CREATE TABLE IF NOT EXISTS samples (
                    ts INTEGER NOT NULL, state TEXT, footprint_bytes INTEGER, cache_gb REAL,
                    in_flight INTEGER, queued INTEGER)""")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_ts ON samples(ts)")
                conn.commit()
            finally:
                conn.close()

    # ---------------------------------------------------------------- writes
    def _write(self, sql, params):
        try:
            with self.lock:
                conn = self._conn()
                try:
                    conn.execute(sql, params)
                    conn.commit()
                finally:
                    conn.close()
        except sqlite3.Error:
            pass  # stats must never break serving

    def log_request(self, model, prompt_tokens=0, completion_tokens=0, latency_ms=0, queue_ms=0,
                    status="ok", attempts=1, stream=False, estimated=False, ts=None, ttft_ms=None, gen_ms=None,
                    cached_tokens=None, images=0, backend=None, client=None, thinking=None):
        self._write(
            "INSERT INTO requests (ts, model, prompt_tokens, completion_tokens, total_tokens, latency_ms,"
            " queue_ms, status, attempts, stream, estimated, ttft_ms, gen_ms, cached_tokens, images, backend, client,"
            " thinking) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (int(ts or time.time()), model, int(prompt_tokens or 0), int(completion_tokens or 0),
             int(prompt_tokens or 0) + int(completion_tokens or 0), int(latency_ms or 0), int(queue_ms or 0),
             status, int(attempts or 1), int(bool(stream)), int(bool(estimated)), ttft_ms, gen_ms,
             cached_tokens, int(images or 0), backend, client, thinking))

    def log_event(self, kind, text, ts=None):
        self._write("INSERT INTO events (ts, kind, text) VALUES (?,?,?)", (int(ts or time.time()), kind, (text or "")[:500]))

    def log_sample(self, state, footprint_bytes, cache_gb, in_flight, queued, ts=None):
        self._write("INSERT INTO samples (ts, state, footprint_bytes, cache_gb, in_flight, queued) VALUES (?,?,?,?,?,?)",
                    (int(ts or time.time()), state, footprint_bytes, cache_gb, in_flight, queued))

    def prune(self, now=None):
        now = int(now or time.time())
        self._write("DELETE FROM samples WHERE ts < ?", (now - SAMPLE_RETENTION_DAYS * 86400,))
        self._write("DELETE FROM events WHERE ts < ?", (now - EVENT_RETENTION_DAYS * 86400,))

    # ----------------------------------------------------------------- reads
    @staticmethod
    def _kpis(rows):
        ok = [r for r in rows if r["status"] == "ok"]
        errors = sum(1 for r in rows if r["status"] == "error")
        rejected = sum(1 for r in rows if r["status"] == "rejected")
        gone = sum(1 for r in rows if r["status"] == "client_gone")
        gen_tok = gen_sec = 0.0
        for r in ok:
            sec = (r["latency_ms"] - (r["queue_ms"] or 0)) / 1000.0
            if sec > 0 and r["completion_tokens"]:
                gen_tok += r["completion_tokens"]
                gen_sec += sec
        prompts = [r["prompt_tokens"] for r in ok if r["prompt_tokens"]]
        done = len(ok) + errors
        timed = [r for r in ok if r["ttft_ms"] is not None]
        # Writing speed: tokens after the first / time after the first. Reading speed: uncached prompt
        # tokens / time to first token. Both summed over requests (long requests weigh more).
        dec_tok = sum(max((r["completion_tokens"] or 0) - 1, 0) for r in timed if r["gen_ms"])
        dec_sec = sum(r["gen_ms"] for r in timed if r["gen_ms"] and (r["completion_tokens"] or 0) > 1) / 1000.0
        pre_tok = sum(max(r["prompt_tokens"] - (r["cached_tokens"] or 0), 1) for r in timed if r["ttft_ms"])
        pre_sec = sum(r["ttft_ms"] for r in timed if r["ttft_ms"]) / 1000.0
        with_cache = [r for r in ok if r["cached_tokens"] is not None and r["prompt_tokens"]]
        return {
            "requests": len(rows), "ok": len(ok), "errors": errors, "rejected": rejected, "client_gone": gone,
            "success_rate": _r(100.0 * len(ok) / done, 2) if done else None,
            "prompt_tokens": sum(r["prompt_tokens"] for r in ok),
            "completion_tokens": sum(r["completion_tokens"] for r in ok),
            "avg_tps": _r(gen_tok / gen_sec, 1) if gen_sec else None,
            "p50_latency_ms": _r(percentile([r["latency_ms"] for r in ok], 50), 0),
            "p95_latency_ms": _r(percentile([r["latency_ms"] for r in ok], 95), 0),
            "p50_queue_ms": _r(percentile([r["queue_ms"] or 0 for r in ok], 50), 0),
            "p95_queue_ms": _r(percentile([r["queue_ms"] or 0 for r in ok], 95), 0),
            "avg_prompt_tokens": _r(sum(prompts) / len(prompts), 0) if prompts else None,
            "max_prompt_tokens": max(prompts) if prompts else None,
            "retries": sum(max((r["attempts"] or 1) - 1, 0) for r in rows),
            "decode_tps": _r(dec_tok / dec_sec, 1) if dec_sec else None,
            "prefill_tps": _r(pre_tok / pre_sec, 0) if pre_sec else None,
            "p50_ttft_ms": _r(percentile([r["ttft_ms"] for r in timed], 50), 0),
            "p95_ttft_ms": _r(percentile([r["ttft_ms"] for r in timed], 95), 0),
            "cache_hit_pct": _r(100.0 * sum(r["cached_tokens"] for r in with_cache)
                                / sum(r["prompt_tokens"] for r in with_cache), 1) if with_cache else None,
            "images": sum(r["images"] or 0 for r in ok),
            "image_requests": sum(1 for r in ok if r["images"]),
            "timed_requests": len(timed),
        }

    def first_request_ts(self):
        conn = self._conn()
        try:
            row = conn.execute("SELECT MIN(ts) m FROM requests").fetchone()
            return row["m"] if row and row["m"] is not None else None
        finally:
            conn.close()

    def _all_time_range(self, now):
        """(span, bucket) covering every stored request: daily buckets up to ~4 months, weekly up to ~2 years,
        then 30-day buckets (charts stay readable)."""
        first = self.first_request_ts() or now
        age = max(now - first, 86400)
        bucket = 86400 if age <= 120 * 86400 else 7 * 86400 if age <= 730 * 86400 else 30 * 86400
        return (age // bucket + 1) * bucket, bucket

    def stats(self, range_key="24h", now=None, gpu_limit_bytes=None, sample_interval=30):
        now = int(now or time.time())
        if range_key == ALL_TIME:
            span, bucket = self._all_time_range(now)
        else:
            range_key = range_key if range_key in RANGES else "24h"
            span, bucket = RANGES[range_key]
        off = time.localtime(now).tm_gmtoff or 0
        nb = span // bucket
        first = (now + off) // bucket - nb + 1
        start = first * bucket - off
        starts = [(first + i) * bucket - off for i in range(nb)]

        conn = self._conn()
        try:
            # The previous period of the same length, for the "vs. before" deltas (none for all time).
            since = start if range_key == ALL_TIME else start - span
            rows = conn.execute(f"SELECT {_COLS} FROM requests WHERE ts >= ? ORDER BY ts", (since,)).fetchall()
            recent = conn.execute(f"SELECT {_COLS} FROM requests ORDER BY ts DESC, id DESC LIMIT 40").fetchall()
            events = conn.execute("SELECT ts, kind, text FROM events WHERE ts >= ? ORDER BY ts DESC, id DESC LIMIT 80",
                                  (now - 30 * 86400,)).fetchall()
            ev_period = conn.execute("SELECT kind, COUNT(*) c FROM events WHERE ts >= ? GROUP BY kind", (start,)).fetchall()
            samples = conn.execute("SELECT ts, state, footprint_bytes, cache_gb, in_flight, queued FROM samples"
                                   " WHERE ts >= ? ORDER BY ts", (start,)).fetchall()
            all_time = conn.execute("SELECT COUNT(*) c, COALESCE(SUM(total_tokens),0) t FROM requests"
                                    " WHERE COALESCE(status,'ok')='ok'").fetchone()
        finally:
            conn.close()

        cur = [r for r in rows if r["ts"] >= start]
        prev = [r for r in rows if r["ts"] < start]

        # ---- per-bucket series
        z = lambda: [0] * nb  # noqa: E731
        prompt, completion, ok_n, err_n, rej_n, gone_n = z(), z(), z(), z(), z(), z()
        lat = [[] for _ in range(nb)]
        tok = [0.0] * nb
        sec = [0.0] * nb
        for r in cur:
            i = (r["ts"] + off) // bucket - first
            if not 0 <= i < nb:
                continue
            if r["status"] == "ok":
                ok_n[i] += 1
                prompt[i] += r["prompt_tokens"]
                completion[i] += r["completion_tokens"]
                lat[i].append(r["latency_ms"])
                s = (r["latency_ms"] - r["queue_ms"]) / 1000.0
                if s > 0 and r["completion_tokens"]:
                    tok[i] += r["completion_tokens"]
                    sec[i] += s
            elif r["status"] == "error":
                err_n[i] += 1
            elif r["status"] == "rejected":
                rej_n[i] += 1
            else:
                gone_n[i] += 1

        # ---- other breakdowns
        models = {}
        for r in cur:
            m = models.setdefault(r["model"] or "unknown", [0, 0, []])
            m[0] += 1
            if r["status"] == "ok":
                m[1] += r["prompt_tokens"] + r["completion_tokens"]
                m[2].append(r)
        by_model = sorted(models.items(), key=lambda kv: -kv[1][1])
        clients = {}
        for r in cur:
            c = clients.setdefault(r["client"] or "unknown", [0, 0])
            c[0] += 1
            if r["status"] == "ok":
                c[1] += r["prompt_tokens"] + r["completion_tokens"]
        by_client = sorted(clients.items(), key=lambda kv: -kv[1][0])
        hours = [0] * 24
        for r in cur:
            hours[time.localtime(r["ts"]).tm_hour] += 1
        hist = [0] * len(PROMPT_BUCKETS)
        for r in cur:
            for j, (_, lo, hi) in enumerate(PROMPT_BUCKETS):
                if lo <= r["prompt_tokens"] < hi:
                    hist[j] += 1
                    break

        # ---- health samples (downsampled) + availability
        groups = 240
        gsz = max(span / groups, sample_interval)
        agg = {}
        for s in samples:
            g = int((s["ts"] - start) // gsz)
            a = agg.setdefault(g, {"n": 0, "ready": 0, "fp": [], "cache": [], "q": 0, "run": 0, "busy": 0})
            a["n"] += 1
            a["ready"] += 1 if s["state"] == "ready" else 0
            if s["footprint_bytes"]:
                a["fp"].append(s["footprint_bytes"])
            if s["cache_gb"] is not None:
                a["cache"].append(s["cache_gb"])
            a["q"] = max(a["q"], s["queued"] or 0)
            a["run"] = max(a["run"], s["in_flight"] or 0)
            a["busy"] += 1 if (s["in_flight"] or 0) > 0 else 0
        gkeys = list(range(int((now - start) // gsz) + 1))  # regular grid; empty slots (proxy down) stay empty
        s_t = [int(start + k * gsz) for k in gkeys]
        availability = None
        if samples:
            # Time-weighted: each sample vouches for the time until the next one (capped, so a gap
            # where the server itself was down counts as downtime). Deliberately unloaded time is excluded.
            cap = max(2 * sample_interval, 70)  # a sample vouches for ~2 intervals at most
            ready_t = unloaded_t = 0.0
            for i, smp in enumerate(samples):
                nxt = samples[i + 1]["ts"] if i + 1 < len(samples) else now
                d = min(max(nxt - smp["ts"], 0), cap)
                if smp["state"] == "ready":
                    ready_t += d
                elif smp["state"] == "unloaded":
                    unloaded_t += d
            total = (now - samples[0]["ts"]) - unloaded_t
            if total >= 3 * sample_interval:
                availability = _r(min(100.0, 100.0 * ready_t / total), 2)

        ev_counts = {r["kind"]: r["c"] for r in ev_period}
        return {
            "range": range_key, "generated": now, "bucket_seconds": bucket,
            "kpis": self._kpis(cur), "prev": self._kpis(prev),
            "counts": {"restarts": ev_counts.get("restart", 0), "ooms": ev_counts.get("oom", 0),
                       "events": sum(ev_counts.values())},
            "availability_pct": availability,
            "series": {
                "t": starts, "prompt": prompt, "completion": completion,
                "ok": ok_n, "error": err_n, "rejected": rej_n, "client_gone": gone_n,
                "p50": [_r(percentile(x, 50), 0) for x in lat], "p95": [_r(percentile(x, 95), 0) for x in lat],
                "tps": [_r(tok[i] / sec[i], 1) if sec[i] else None for i in range(nb)],
            },
            "samples": {
                "t": s_t,
                "footprint_gb": [_r(sum(agg[k]["fp"]) / len(agg[k]["fp"]) / 1024 ** 3, 2) if k in agg and agg[k]["fp"] else None for k in gkeys],
                "cache_gb": [_r(sum(agg[k]["cache"]) / len(agg[k]["cache"]), 2) if k in agg and agg[k]["cache"] else None for k in gkeys],
                "queued": [agg[k]["q"] if k in agg else None for k in gkeys],
                "running": [agg[k]["run"] if k in agg else None for k in gkeys],
                "busy_pct": [round(100.0 * agg[k]["busy"] / agg[k]["n"]) if k in agg else None for k in gkeys],
                "gpu_limit_gb": _r(gpu_limit_bytes / 1024 ** 3, 2) if gpu_limit_bytes else None,
            },
            "by_model": {"labels": [m for m, _ in by_model], "requests": [v[0] for _, v in by_model],
                         "tokens": [v[1] for _, v in by_model],
                         "stats": [{k: self._kpis(v[2])[k] for k in ("decode_tps", "prefill_tps", "p50_ttft_ms",
                                                                     "p50_latency_ms", "avg_tps")} for _, v in by_model]},
            "by_client": {"labels": [c for c, _ in by_client], "requests": [v[0] for _, v in by_client],
                          "tokens": [v[1] for _, v in by_client]},
            "by_hour": {"labels": [f"{h:02d}" for h in range(24)], "counts": hours},
            "prompt_hist": {"labels": [b[0] for b in PROMPT_BUCKETS], "counts": hist},
            "recent": [{
                "ts": r["ts"], "model": r["model"], "prompt": r["prompt_tokens"], "completion": r["completion_tokens"],
                "latency_ms": r["latency_ms"], "queue_ms": r["queue_ms"], "status": r["status"],
                "attempts": r["attempts"], "stream": bool(r["stream"]), "estimated": bool(r["estimated"]),
                "tps": _r(r["completion_tokens"] / ((r["latency_ms"] - r["queue_ms"]) / 1000.0), 1)
                if r["status"] == "ok" and r["completion_tokens"] and r["latency_ms"] - r["queue_ms"] > 0 else None,
                "ttft_ms": r["ttft_ms"], "cached": r["cached_tokens"], "images": r["images"],
                "backend": r["backend"], "client": r["client"], "thinking": r["thinking"],
                "prefill_tps": _r(_speeds(r)[0], 0) if r["status"] == "ok" else None,
                "decode_tps": _r(_speeds(r)[1], 1) if r["status"] == "ok" else None,
            } for r in recent],
            "events": [{"ts": e["ts"], "kind": e["kind"], "text": e["text"]} for e in events],
            "all_time": {"requests": all_time["c"], "tokens": all_time["t"], "since": self.first_request_ts()},
            # Health samples (memory, busy time, availability) are kept SAMPLE_RETENTION_DAYS only.
            "samples_since": samples[0]["ts"] if samples else None,
            "sample_retention_days": SAMPLE_RETENTION_DAYS,
        }
