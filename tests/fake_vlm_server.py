#!/usr/bin/env python3
"""Stand-in for mlx_vlm.server used by the proxy tests. Accepts the same command-line options.

- /health reports model_ready only after a short "load" (like the real server, whose port opens first).
- Chat replies "vlm images=<n> temp=<temperature>" so tests can see which server answered, how many
  images reached it and which sampling settings were sent.
- FAKE_VLM_FAIL=1: exit right away, as if the model could not be loaded.
- FAKE_VLM_MAX_PROMPT_CHARS=<n>: prompts longer than this are refused like mlx_vlm's prefix cache does when
  memory is short (an SSE error event for streams, HTTP 500 otherwise). Prompt sizes are logged to
  fake_prompts.txt; max_tokens, thinking_budget and the first message to fake_bodies.jsonl.
- FAKE_VLM_METAL_OOM=1: with FAKE_VLM_MAX_PROMPT_CHARS, refuse with the GPU's own out-of-memory error instead
  (what mlx_vlm answers when Metal runs out of memory while reading a long prompt)."""
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def arg(name, default=None):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else default


STATE_DIR = os.environ.get("FAKE_STATE_DIR", ".")
PORT = int(arg("--port", "8090"))
with open(os.path.join(STATE_DIR, "fake_args.txt"), "a") as f:
    f.write("VLM " + " ".join(sys.argv[1:]) + f" APC={os.environ.get('APC_ENABLED')}"
            f" TQT={os.environ.get('MLX_VLM_TOKEN_QUEUE_TIMEOUT')}\n")
with open(os.path.join(STATE_DIR, "fake_pids.txt"), "a") as f:
    f.write(f"{os.getpid()}\n")
if os.environ.get("FAKE_VLM_FAIL"):
    sys.stderr.write("ValueError: Model type qwen9 not supported.\n")
    sys.exit(1)
STARTED = time.time()


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/cache/stats":
            return self._json({"enabled": True, "resident_bytes": 3 * 1024 ** 3 // 2, "memory_max_bytes": 6 * 1024 ** 3,
                               "lookups_hit": 4, "lookups_miss": 1, "matched_tokens": 1234, "token_hit_rate": 0.9})
        if self.path == "/health":
            self._json({"status": "healthy", "model_ready": time.time() - STARTED > 0.8, "preload_failures": {}})
        else:
            self._json({"object": "list", "data": [{"id": arg("--model", "fake")}]})

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        chars = len(json.dumps(data.get("messages", [])))
        with open(os.path.join(STATE_DIR, "fake_prompts.txt"), "a") as f:
            f.write(f"{chars}\n")
        msgs = data.get("messages") or [{}]
        with open(os.path.join(STATE_DIR, "fake_bodies.jsonl"), "a") as f:
            f.write(json.dumps({"max_tokens": data.get("max_tokens"), "thinking_budget": data.get("thinking_budget"),
                                "first": msgs[0], "count": len(msgs), "reasoning_effort": data.get("reasoning_effort"),
                                "enable_thinking": data.get("enable_thinking"),
                                "chat_template_kwargs": data.get("chat_template_kwargs")}) + "\n")
        if "SLOW" in json.dumps(msgs[-1]):  # a long generation
            time.sleep(2)
        limit = int(os.environ.get("FAKE_VLM_MAX_PROMPT_CHARS") or 0)
        if limit and chars > limit:
            err = ("The request cannot fit the APC prefill memory budget even alone. "
                   "Reduce the context length or memory reserve.")
            if os.environ.get("FAKE_VLM_METAL_OOM"):
                err = ("[METAL] Command buffer execution failed: Insufficient Memory "
                       "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory).")
            if data.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b": keepalive\n\n")
                self.wfile.write(f"data: {json.dumps({'error': err})}\n\n".encode())
                return
            return self._json({"detail": f"Generation failed: {err}"}, 500)
        if data.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {"choices": [{"delta": {"content": "vlm streamed"}, "finish_reason": None}]}
            done = {"choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": int(chars / 3.3), "completion_tokens": 2, "total_tokens": 0}}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: {json.dumps(done)}\n\ndata: [DONE]\n\n".encode())
            return
        images = sum(1 for m in data.get("messages", []) if isinstance(m.get("content"), list)
                     for p in m["content"] if p.get("type") in ("image_url", "input_image", "image"))
        content = f"vlm images={images} temp={data.get('temperature')}"
        self._json({"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 3, "total_tokens": 53}})


ThreadingHTTPServer.daemon_threads = True
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
