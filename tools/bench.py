#!/usr/bin/env python3
"""Quick speed check of a running LocalLLMServer (or any OpenAI-compatible server).

  /usr/bin/python3 tools/bench.py                    # localhost:8080, default model
  /usr/bin/python3 tools/bench.py --url http://m1-pro.local:8080 --model mlx-community/Qwen3.8-27B-4bit

Prints writing speed (tokens/s after the first token) for prose, code and SQL, best of 2 runs each, with
thinking off so the numbers compare across machines and settings. Run it when nothing else uses the model.
"""
import argparse
import json
import time
import urllib.request

PROMPTS = [
    ("prose", "Write a 300-word explanation of how a data lakehouse medallion architecture works."),
    ("code", "Write a Python function that reads a CSV of orders (date, store, category, amount) "
             "and returns monthly totals per category. Include type hints and a docstring."),
    ("SQL", "Write a SQL query that finds the top 5 stores by sales per month for 2026, using a "
            "window function. Explain it briefly."),
]


def run(url, model, prompt, n):
    body = {"stream": True, "stream_options": {"include_usage": True}, "max_tokens": n, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}, "enable_thinking": False,
            "messages": [{"role": "user", "content": prompt}]}
    if model:
        body["model"] = model
    t0, first, chunks, usage = time.perf_counter(), None, 0, {}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for c in ev.get("choices") or []:
                d = c.get("delta") or {}
                if d.get("content") or d.get("reasoning"):
                    chunks += 1
                    first = first or time.perf_counter()
    end = time.perf_counter()
    tokens = usage.get("completion_tokens") or chunks
    return (tokens - 1) / (end - first), first - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--model", default=None)
    ap.add_argument("--tokens", type=int, default=300)
    a = ap.parse_args()
    run(a.url, a.model, "Say hi.", 8)  # warm-up (loads the model if needed)
    results = []
    for name, prompt in PROMPTS:
        best = max(run(a.url, a.model, prompt, a.tokens) for _ in range(2))
        results.append(best[0])
        print(f"{name:6s} writing {best[0]:5.1f} tok/s   first token {best[1]:.2f} s")
    print(f"average writing {sum(results) / len(results):.1f} tok/s")


if __name__ == "__main__":
    main()
