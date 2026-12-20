#!/usr/bin/env python3
"""Compare the two serving modes of a model that has a drafter, on this machine, with agent-like traffic.

  single   = with the drafter, one request at a time (today's default)
  parallel = without the drafter, MAX_CONCURRENT requests at once (see "drafter_mode" in the README)

  /usr/bin/python3 tools/bench_serving.py                       # localhost:8080, the loaded model
  /usr/bin/python3 tools/bench_serving.py --quick --out /tmp/bench.json

It switches the server with POST /admin/serving_mode (the model reloads, ~20-40 s), runs the same scenarios in
each mode and prints a comparison plus a recommendation. At the end it puts the server back in the mode it was
in (--leave single|parallel to choose). Run it only while nothing else uses the model: it waits for the server
to be idle before each scenario, but other requests would still distort the numbers.

Scenarios (each prompt starts with a random tag, so the prefix cache can't help):
  alone-short   one request: ~1.5k-token prompt, 300-token reply
  alone-long    one request: ~12k-token prompt (an agent turn), 600-token reply
  pair          a long request, and 2 s later a short one: does the short one have to wait?
  burst4        2 long + 2 short at the same moment
"""
import argparse
import json
import random
import statistics
import string
import threading
import time
import urllib.error
import urllib.request

WORDS = ("pipeline table merchant transaction schema partition delta stream batch window aggregate join filter "
         "customer account balance ledger invoice refund category monthly report dashboard metric latency token "
         "cache prompt model agent request reply budget schedule retry timeout queue worker node cluster").split()


def filler(tokens, seed):
    """Text of roughly `tokens` tokens: numbered log-like lines (about 4 characters per token)."""
    rnd = random.Random(seed)
    lines, size, i = [], 0, 0
    while size < tokens * 4:
        i += 1
        line = f"{i:05d} " + " ".join(rnd.choice(WORDS) for _ in range(rnd.randint(8, 16))) + "."
        lines.append(line)
        size += len(line) + 1
    return "\n".join(lines)


def prompt(kind):
    tag = "".join(random.choice(string.ascii_lowercase) for _ in range(12))
    if kind == "long":
        ctx = filler(12000, tag)
        ask = ("Above is a work log. Write a detailed report of at least 900 words: themes, anomalies, and a "
               "recommended plan with numbered steps.")
        return f"[{tag}]\n{ctx}\n\n{ask}", 600
    ctx = filler(1500, tag)
    return f"[{tag}]\n{ctx}\n\nSummarise the log above in about 250 words.", 300


def http_json(url, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def one_request(base, model, kind, out, start_delay=0.0):
    time.sleep(start_delay)
    text, max_tokens = prompt(kind)
    body = {"model": model, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": max_tokens,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, "enable_thinking": False,
            "messages": [{"role": "user", "content": text}]}
    rec = {"kind": kind, "sent": time.time(), "busy_retries": 0}
    t0, first, usage = time.perf_counter(), None, {}
    data = json.dumps(body).encode()
    try:
        while True:  # "busy, try again" (429) is what a proxy would wait out: retry like one, counted as waiting
            req = urllib.request.Request(base + "/v1/chat/completions", data,
                                         {"Content-Type": "application/json", "X-Client": "bench-serving"})
            try:
                r = urllib.request.urlopen(req, timeout=3600)
                break
            except urllib.error.HTTPError as e:
                if e.code != 429 or time.perf_counter() - t0 > 3600:
                    raise
                rec["busy_retries"] += 1
                time.sleep(2)
        with r:
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                try:
                    ev = json.loads(line[5:])
                except ValueError:
                    continue
                usage = ev.get("usage") or usage
                for c in ev.get("choices") or []:
                    d = c.get("delta") or {}
                    if first is None and (d.get("content") or d.get("reasoning_content") or d.get("reasoning")):
                        first = time.perf_counter()
    except (urllib.error.URLError, OSError) as e:
        rec["error"] = str(e)
    end = time.perf_counter()
    n = (usage or {}).get("completion_tokens") or 0
    rec.update(total_s=round(end - t0, 2), ttft_s=round(first - t0, 2) if first else None, tokens=n,
               prompt_tokens=(usage or {}).get("prompt_tokens"),
               tps=round((n - 1) / (end - first), 2) if first and n > 1 and end > first else None)
    out.append(rec)


def wait_idle(base, timeout=1800):
    end = time.time() + timeout
    while time.time() < end:
        info = http_json(base + "/admin/info")
        if info.get("state") == "ready" and not info.get("in_flight") and not info.get("queued") \
                and not info.get("serving_mode_pending"):
            return info
        time.sleep(2)
    raise SystemExit("the server didn't become idle; nothing measured")


def set_mode(base, mode):
    r = http_json(base + "/admin/serving_mode", {"mode": mode})
    if not r.get("ok"):
        raise SystemExit(f"cannot switch to {mode}: {r}")
    end = time.time() + 600
    while time.time() < end:
        info = http_json(base + "/admin/info")
        if info.get("serving_mode") == mode and info.get("state") == "ready" and not info.get("serving_mode_pending"):
            return
        time.sleep(2)
    raise SystemExit(f"the server didn't come back in {mode} mode within 10 minutes")


SCENARIOS = {
    "alone-short": [("short", 0)],
    "alone-long": [("long", 0)],
    "pair": [("long", 0), ("short", 2)],
    "burst4": [("long", 0), ("long", 0), ("short", 0), ("short", 0)],
}


def run_scenario(base, model, plan):
    wait_idle(base)
    out, threads, t0 = [], [], time.time()
    for kind, delay in plan:
        t = threading.Thread(target=one_request, args=(base, model, kind, out, delay))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    toks = sum(r["tokens"] for r in out)
    span = max(r["sent"] + r["total_s"] for r in out) - t0
    shorts = [r["total_s"] for r in out if r["kind"] == "short"]
    return {"requests": sorted(out, key=lambda r: r["sent"]), "makespan_s": round(span, 1),
            "mean_s": round(statistics.mean(r["total_s"] for r in out), 1),
            "max_s": round(max(r["total_s"] for r in out), 1),
            "short_mean_s": round(statistics.mean(shorts), 1) if shorts else None,
            "tokens_per_s_total": round(toks / span, 2) if span else None,
            "errors": sum(1 for r in out if r.get("error"))}


def recommend(res):
    """single | parallel | auto, with the reasons."""
    s, p = res["single"], res["parallel"]

    def ratio(name, key="mean_s"):
        return max(0.1, p[name][key] or 0.1) / max(0.1, s[name][key] or 0.1)
    alone = (ratio("alone-long") + ratio("alone-short")) / 2
    busy = (ratio("pair") + ratio("burst4")) / 2
    short_wait = ratio("pair", "short_mean_s")
    why = [f"alone: parallel takes {alone:.2f}x the time of single",
           f"busy (pair + burst4): parallel takes {busy:.2f}x the time of single (mean per request)",
           f"a short request behind a long one: parallel takes {short_wait:.2f}x the time of single"]
    if busy >= 0.9:
        return "single", why + ["parallel doesn't make busy periods faster: keep the drafter"]
    if alone <= 1.15:
        return "parallel", why + ["parallel is clearly faster when busy and barely slower alone: use it always"]
    return "auto", why + ["parallel is faster when busy but slower alone: switch modes by load (needs the proxy's auto policy)"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--model", default=None, help="default: the model loaded now")
    ap.add_argument("--quick", action="store_true", help="skip alone-long and run each scenario once")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--leave", choices=("original", "single", "parallel"), default="original")
    ap.add_argument("--out", default=None, help="write the full results as JSON here")
    a = ap.parse_args()
    base = a.url.rstrip("/")
    info = wait_idle(base)
    if not info.get("serving_modes"):
        raise SystemExit("the loaded model has no drafter, so there is only one serving mode to measure")
    model, original = a.model or info.get("loaded"), info.get("serving_mode", "single")
    names = [n for n in SCENARIOS if not (a.quick and n == "alone-long")]
    res = {"model": model, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "single": {}, "parallel": {}}
    try:
        for mode in ("single", "parallel"):
            print(f"== {mode}: switching (model reloads)...", flush=True)
            set_mode(base, mode)
            one_request(base, model, "short", [])  # warm-up
            for name in names:
                runs = [run_scenario(base, model, SCENARIOS[name]) for _ in range(max(1, a.rounds))]
                best = min(runs, key=lambda r: r["mean_s"])
                res[mode][name] = best
                print(f"   {name:12s} mean {best['mean_s']:7.1f}s  max {best['max_s']:7.1f}s  "
                      f"span {best['makespan_s']:7.1f}s  {best['tokens_per_s_total'] or 0:6.1f} tok/s"
                      + (f"  short {best['short_mean_s']}s" if best["short_mean_s"] is not None and len(SCENARIOS[name]) > 1 else "")
                      + (f"  ERRORS {best['errors']}" if best["errors"] else ""), flush=True)
    finally:
        leave = original if a.leave == "original" else a.leave
        try:
            set_mode(base, leave)
            print(f"== left the server in {leave} mode")
        except SystemExit as e:
            print(f"!! could not restore {leave} mode: {e}")
    if a.quick:
        for m in ("single", "parallel"):
            res[m]["alone-long"] = res[m]["alone-short"]
    verdict, why = recommend(res)
    res["recommendation"], res["reasons"] = verdict, why
    print(f"\nRecommendation: {verdict}\n  - " + "\n  - ".join(why))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Full results: {a.out}")


if __name__ == "__main__":
    main()
