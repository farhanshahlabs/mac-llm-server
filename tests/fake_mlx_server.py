#!/usr/bin/env python3
"""Stand-in for mlx_lm.server used by the proxy tests. Accepts the same command-line options.

Behaviour is chosen by a keyword in the last user message:
  CRASH_ONCE   exit abruptly the first time (per marker file), print an OOM error first
  WEDGE_ONCE   print a Metal OOM traceback but stay alive and stop answering (first time only)
  SLOW         take 1.5 s (SLOW6: 6 s)
  HANG_FOREVER never answer (a runaway, non-streaming generation)
  STREAM       stream 5 SSE chunks, 0.3 s apart, then [DONE]
  STREAM_CUT   stream 2 chunks then die without [DONE] (first time only)
  BIGCACHE     log a 3 GB prompt cache line (like mlx_lm.server does after a request)
  ECHO_TOKENS  reply with the max_tokens value it received
  ECHO_PROMPT  reply with the last user message itself
otherwise answers "ok" immediately."""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def arg(name, default=None):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else default


STATE_DIR = os.environ.get("FAKE_STATE_DIR", ".")
PORT = int(arg("--port", "8090"))
WEDGED = threading.Event()
with open(os.path.join(STATE_DIR, "fake_args.txt"), "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\n")
with open(os.path.join(STATE_DIR, "fake_pids.txt"), "a") as f:
    f.write(f"{os.getpid()}\n")


def first_time(name):
    marker = os.path.join(STATE_DIR, name)
    if os.path.exists(marker):
        return False
    open(marker, "w").close()
    return True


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
        self._json({"object": "list", "data": [{"id": arg("--model", "fake")}]})

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if any(isinstance(m.get("content"), list) and any(p.get("type") != "text" for p in m["content"])
               for m in data.get("messages", [])):
            # like the real mlx_lm.server with a model it has no image processor for
            self._json({"error": "Only 'text' content type is supported."}, 404)
            return
        text = " ".join(str(m.get("content")) for m in data.get("messages", []))
        if WEDGED.is_set():
            time.sleep(3600)
        if "CRASH_ONCE" in text and first_time("crashed"):
            sys.stderr.write("RuntimeError: [METAL] Command buffer execution failed: Insufficient Memory "
                             "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)\n")
            sys.stderr.flush()
            os._exit(1)
        if "WEDGE_ONCE" in text and first_time("wedged"):
            sys.stderr.write("Exception in thread Thread-1 (_generate):\nRuntimeError: [METAL] Command buffer "
                             "execution failed: Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)\n")
            sys.stderr.flush()
            WEDGED.set()
            time.sleep(3600)
        if "HANG_FOREVER" in text:
            time.sleep(3600)  # a runaway generation: never answers
        if "SLOW6" in text:  # a long generation (6 s)
            time.sleep(6)
        elif "SLOW" in text:
            time.sleep(1.5)
        if "STREAM" in text and data.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            cut = "STREAM_CUT" in text and first_time("cut")
            for i in range(5):
                self.wfile.write(f'data: {{"choices":[{{"delta":{{"content":"t{i} "}}}}]}}\n\n'.encode())
                self.wfile.flush()
                time.sleep(0.3)
                if cut and i == 1:
                    os._exit(1)
            self.wfile.write(b"data: [DONE]\n\n")
            return
        if "BIGCACHE" in text:
            sys.stderr.write("2026-01-01 00:00:00,000 - INFO - Prompt Cache: 1 sequences, 3.00 GB\n")
            sys.stderr.flush()
        content = f"max_tokens={data.get('max_tokens')}" if "ECHO_TOKENS" in text else "ok"
        if "ECHO_PROMPT" in text:  # the whole last user message, as the model received it
            content = text
        self._json({"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}})


ThreadingHTTPServer.daemon_threads = True
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
