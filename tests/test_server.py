"""End-to-end tests: the real server.py against a fake mlx_lm.server (tests/fake_mlx_server.py).

Run:  /usr/bin/python3 -m unittest discover -s tests -v     (from the LocalLLMServer folder)
Uses the same Python the launchd job uses, so 3.9 compatibility is exercised."""
import http.client
import http.server
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import zipfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FAKE = os.path.join(HERE, "fake_mlx_server.py")
FAKE_VLM = os.path.join(HERE, "fake_vlm_server.py")
PY = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else sys.executable
os.chmod(FAKE, 0o755)  # the proxy executes it directly, like the real mlx_lm.server
os.chmod(FAKE_VLM, 0o755)
FAKE_UV = os.path.join(HERE, "fake_uv.py")
os.chmod(FAKE_UV, 0o755)
GiB = 1024 ** 3
PROFILE ={"hw": {"total_ram": 32 * GiB, "gpu_limit": 25 * GiB},
           "model": {"weights_bytes": 15 * GiB, "kv_bytes_per_token": 65536, "max_context": 262144}}

sys.path.insert(0, ROOT)
import mlx_profile  # noqa: E402


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ProxyCase(unittest.TestCase):
    server_bin = FAKE
    extra_env = {}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        for d in ("data", "logs", "state"):
            os.makedirs(os.path.join(t, d))
        self.port, self.up_port = free_port(), free_port()
        self.state_dir = os.path.join(t, "state")
        self.data_dir = os.path.join(t, "data")
        self.env = dict(os.environ, **{
            "LLM_SERVER_SERVER_BIN": self.server_bin, "LLM_SERVER_LISTEN_PORT": str(self.port),
            "LLM_SERVER_LISTEN_HOST": "127.0.0.1", "LLM_SERVER_UPSTREAM_PORT": str(self.up_port),
            "LLM_SERVER_DATA_DIR": self.data_dir, "LLM_SERVER_LOG_DIR": os.path.join(t, "logs"),
            "FAKE_STATE_DIR": self.state_dir, "LLM_SERVER_CONFIG": os.path.join(t, "no_config.json"), "LLM_SERVER_DEFAULT_MODEL": "fake/model",
            "LLM_SERVER_PROFILE_JSON": json.dumps(PROFILE), "LLM_SERVER_SUPERVISE_INTERVAL": "0.3",
            "LLM_SERVER_QUICK_CRASH_SECONDS": "1", "LLM_SERVER_BACKOFF_CAP": "2", "LLM_SERVER_KEEP_AWAKE": "0",
            "LLM_SERVER_CANARY_INTERVAL": "3600", "LLM_SERVER_RECOVERY_WAIT": "40", "LLM_SERVER_LOAD_TIMEOUT": "40",
            "LLM_SERVER_MAX_ATTEMPTS": "4", "PYTHONUNBUFFERED": "1",
            "LLM_SERVER_REJECT_WHEN_BUSY": "0", "LLM_SERVER_CACHE_IDLE_RESTART": "0",
            "LLM_SERVER_REQUIRE_DOWNLOADED": "0",  # fake model names aren't in the HF cache
            "LLM_SERVER_RUNTIME_UPDATES": "off"})  # never ask PyPI during tests
        self.env.update(self.extra_env)
        self.proxy = None

    def start(self, wait_ready=True):
        self.proxy = subprocess.Popen([PY, os.path.join(getattr(self, "root", ROOT), "server.py")], env=self.env,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if wait_ready:
            self.wait_ready()

    def tearDown(self):
        if self.proxy and self.proxy.poll() is None:
            self.proxy.send_signal(signal.SIGTERM)
            try:
                self.proxy.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proxy.kill()
        for pid in self.pids():
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        self.tmp.cleanup()

    # ---- helpers
    def pids(self):
        try:
            return [int(x) for x in open(os.path.join(self.state_dir, "fake_pids.txt")).read().split()]
        except OSError:
            return []

    def args_lines(self):
        try:
            return open(os.path.join(self.state_dir, "fake_args.txt")).read().strip().splitlines()
        except OSError:
            return []

    def alive(self, pid):
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def req(self, method, path, body=None, timeout=60):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        conn.request(method, path, body=json.dumps(body) if body is not None else None,
                     headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, data

    def status(self):
        return json.loads(self.req("GET", "/admin/status", timeout=5)[1])

    def wait_ready(self, timeout=30):
        end = time.time() + timeout
        while time.time() < end:
            try:
                if self.req("GET", "/admin/health", timeout=2)[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(0.2)
        self.fail("proxy never became ready")

    def chat(self, text, **extra):
        body = {"model": "fake/model", "messages": [{"role": "user", "content": text}]}
        body.update(extra)
        status, data = self.req("POST", "/v1/chat/completions", body)
        return status, json.loads(data)

    def wait_for(self, cond, timeout=20, msg="condition"):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return
            time.sleep(0.2)
        self.fail(f"timed out waiting for {msg}")


class TestNormalOperation(ProxyCase):
    def test_request_works_and_child_gets_profile_limits(self):
        self.start()
        status, data = self.chat("hello")
        self.assertEqual(status, 200)
        self.assertEqual(data["choices"][0]["message"]["content"], "ok")
        expect = mlx_profile.compute_profile(PROFILE["hw"], PROFILE["model"])
        line = self.args_lines()[0]
        self.assertIn(f"--prompt-cache-bytes {expect['prompt_cache_bytes']}", line)
        self.assertIn("--prompt-cache-size 1", line)
        self.assertIn(f"--prefill-step-size {expect['prefill_step_size']}", line)
        self.assertIn(f"--max-tokens {expect['default_max_tokens']}", line)
        st = self.status()
        self.assertEqual(st["state"], "ready")
        self.assertEqual(st["max_context_tokens"], expect["max_context_tokens"])

    def test_oversized_prompt_is_rejected_cleanly_and_model_stays_up(self):
        self.start()
        limit = mlx_profile.compute_profile(PROFILE["hw"], PROFILE["model"])["max_context_tokens"]
        status, data = self.chat("x" * int(limit * 4))
        self.assertEqual(status, 400)
        self.assertEqual(data["error"]["code"], "context_length_exceeded")
        self.assertEqual(self.status()["restarts"], 0)
        self.assertEqual(self.chat("hello")[0], 200)

    def test_max_tokens_is_clamped_to_remaining_room(self):
        self.start()
        limit = mlx_profile.compute_profile(PROFILE["hw"], PROFILE["model"])["max_context_tokens"]
        _, data = self.chat("ECHO_TOKENS", max_tokens=10 ** 7)
        got = int(data["choices"][0]["message"]["content"].split("=")[1])
        self.assertLess(got, limit)
        self.assertGreater(got, limit - 1000)

    def test_requests_are_served_one_at_a_time_in_order(self):
        import threading
        self.start()
        results, t0 = [], time.time()

        def go():
            results.append((self.chat("SLOW")[0], time.time() - t0))
        threads = [threading.Thread(target=go) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual([r[0] for r in results], [200, 200])
        self.assertGreater(max(r[1] for r in results), 2.8)  # 2 x 1.5 s, serialized

    def test_streaming_reaches_client_incrementally(self):
        self.start()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("POST", "/v1/chat/completions", body=json.dumps(
            {"model": "fake/model", "stream": True, "messages": [{"role": "user", "content": "STREAM"}]}))
        t0 = time.time()
        r = conn.getresponse()
        first = r.readline()
        t_first = time.time() - t0
        rest = r.read()
        total = time.time() - t0
        self.assertIn(b"t0", first)
        self.assertLess(t_first, 0.9)
        self.assertGreater(total, 1.2)
        self.assertIn(b"[DONE]", rest)


class TestRecovery(ProxyCase):
    def test_crash_is_retried_transparently_and_limits_shrink(self):
        self.start()
        status, data = self.chat("CRASH_ONCE please")
        self.assertEqual(status, 200)  # client never sees the crash
        self.assertEqual(data["choices"][0]["message"]["content"], "ok")
        st = self.status()
        self.assertGreaterEqual(st["restarts"], 1)
        self.assertLess(st["safety"], 1.0)  # OOM text in the log => smaller limits next time
        caches = [int(l.split("--prompt-cache-bytes ")[1].split()[0]) for l in self.args_lines()]
        self.assertEqual(len(caches), 2)
        self.assertLess(caches[1], caches[0])

    def test_wedged_generation_thread_is_detected_from_the_log(self):
        self.start()
        status, data = self.chat("WEDGE_ONCE please")
        self.assertEqual(status, 200)
        self.assertEqual(data["choices"][0]["message"]["content"], "ok")
        self.assertGreaterEqual(self.status()["restarts"], 1)
        self.assertEqual(len(set(self.pids())), 2)  # old child replaced by a new one

    def test_client_hanging_up_never_restarts_the_model(self):
        self.start()
        body = json.dumps({"model": "fake/model", "stream": True,
                           "messages": [{"role": "user", "content": "STREAM"}]})
        s = socket.create_connection(("127.0.0.1", self.port))
        s.sendall((f"POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\n"
                   f"Content-Length: {len(body)}\r\n\r\n{body}").encode())
        s.settimeout(10)
        got = b""
        while b"t0" not in got:  # headers arrive first, then the first streamed chunk
            chunk = s.recv(4096)
            self.assertTrue(chunk, "connection closed before the first chunk")
            got += chunk
        s.close()  # client leaves mid-stream
        time.sleep(2.5)
        self.assertEqual(self.status()["restarts"], 0)
        self.assertEqual(len(set(self.pids())), 1)
        self.assertEqual(self.chat("hello")[0], 200)

    def test_stream_cut_short_ends_with_error_and_done_then_recovers(self):
        self.start()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("POST", "/v1/chat/completions", body=json.dumps(
            {"model": "fake/model", "stream": True, "messages": [{"role": "user", "content": "STREAM_CUT"}]}))
        data = conn.getresponse().read()
        self.assertIn(b"upstream_interrupted", data)
        self.assertTrue(data.rstrip().endswith(b"[DONE]"))
        self.wait_for(lambda: self.status()["state"] == "ready" and self.status()["restarts"] >= 1, msg="recovery")
        self.assertEqual(self.chat("hello")[0], 200)

    def test_queued_requests_survive_a_crash(self):
        import threading
        self.start()
        out = []
        ts = [threading.Thread(target=lambda t=t: out.append(self.chat(t)[0])) for t in ("CRASH_ONCE", "hello", "hello")]
        for t in ts:
            t.start()
            time.sleep(0.1)
        for t in ts:
            t.join()
        self.assertEqual(out, [200, 200, 200])


class TestAbandonedRequests(ProxyCase):
    extra_env = {"LLM_SERVER_ABANDON_GRACE": "2"}

    def test_runaway_request_of_a_departed_client_is_cancelled_and_the_queue_moves_on(self):
        import threading
        self.start()
        body = json.dumps({"model": "fake/model", "messages": [{"role": "user", "content": "HANG_FOREVER"}]})
        a = socket.create_connection(("127.0.0.1", self.port))
        a.sendall((f"POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\n"
                   f"Content-Length: {len(body)}\r\n\r\n{body}").encode())
        self.wait_for(lambda: self.status()["in_flight"] == 1, msg="the runaway request to start")
        result = {}

        def second():
            t0 = time.time()
            result["status"] = self.chat("hello")[0]
            result["secs"] = time.time() - t0
        th = threading.Thread(target=second)
        th.start()
        time.sleep(1)  # the second client is now queued behind the runaway
        a.close()      # first client gives up (like a client-side timeout)
        th.join(60)
        self.assertEqual(result.get("status"), 200)
        self.assertLess(result["secs"], 40)  # seconds, not the ~45 minutes the old behaviour cost
        st = self.status()
        self.assertEqual(st["restarts"], 0)  # a cancellation is not a crash
        self.assertEqual(len(set(self.pids())), 2)  # the runaway's model process was replaced
        log = open(os.path.join(self.tmp.name, "logs", "mlxserver-child.log")).read()
        self.assertIn("cancelling its generation", log)

    def test_client_that_stays_connected_is_never_cancelled(self):
        self.start()
        self.assertEqual(self.chat("SLOW")[0], 200)  # 1.5 s generation, well past the grace period check interval
        self.assertEqual(len(set(self.pids())), 1)


class TestAbandonedWhileOthersRun(ProxyCase):
    extra_env = {"LLM_SERVER_ABANDON_GRACE": "1", "LLM_SERVER_REJECT_WHEN_BUSY": "1", "LLM_SERVER_MAX_CONCURRENT": "2"}

    def test_cancelling_an_abandoned_request_waits_until_no_one_else_is_generating(self):
        self.start()
        out = {}
        t = threading.Thread(target=lambda: out.__setitem__("a", self.chat("SLOW6")[0]))
        t.start()
        self.wait_for(lambda: self.status()["in_flight"] == 1, msg="long request running")
        body = json.dumps({"model": "fake/model", "messages": [{"role": "user", "content": "HANG_FOREVER"}]})
        b = socket.create_connection(("127.0.0.1", self.port))
        b.sendall((f"POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\n"
                   f"Content-Length: {len(body)}\r\n\r\n{body}").encode())
        self.wait_for(lambda: self.status()["in_flight"] == 2, msg="runaway request running too")
        b.close()          # its client gives up
        time.sleep(3)      # well past the 1 s grace
        self.assertEqual(len(set(self.pids())), 1)  # the model was NOT reloaded under the other request
        t.join(30)
        self.assertEqual(out.get("a"), 200)       # the long request finished normally
        self.wait_for(lambda: len(set(self.pids())) == 2, timeout=20, msg="runaway cancelled afterwards")
        self.wait_for(lambda: self.status()["state"] == "ready", timeout=30, msg="ready again")


class TestSamplingDefaults(ProxyCase):
    def make_model_dir(self, cfg):
        d = os.path.join(self.tmp.name, "model")
        os.makedirs(d, exist_ok=True)
        json.dump(cfg, open(os.path.join(d, "generation_config.json"), "w"))
        self.env["LLM_SERVER_DEFAULT_MODEL"] = d

    def test_server_gets_the_models_own_sampling_settings(self):
        self.make_model_dir({"do_sample": True, "temperature": 0.6, "top_p": 0.9, "top_k": 40})
        self.start()
        line = self.args_lines()[0]
        for flag in ("--temp 0.6", "--top-p 0.9", "--top-k 40"):
            self.assertIn(flag, line)

    def test_can_be_switched_off(self):
        self.make_model_dir({"do_sample": True, "temperature": 0.6})
        self.env["LLM_SERVER_MODEL_SAMPLING_DEFAULTS"] = "0"
        self.start()
        self.assertNotIn("--temp", self.args_lines()[0])


class TestBusyAndIdle(ProxyCase):
    extra_env = {"LLM_SERVER_REJECT_WHEN_BUSY": "1", "LLM_SERVER_CACHE_IDLE_RESTART": "3",
                 "LLM_SERVER_BUSY_RETRY_AFTER": "45"}

    def _two_at_once(self, first_text, second_text):
        import threading
        first = []
        t = threading.Thread(target=lambda: first.append(self.chat(first_text)[0]))
        t.start()
        time.sleep(0.5)
        second = self.chat(second_text)
        t.join()
        self.assertEqual(first, [200])
        return second

    def test_small_requests_run_side_by_side_when_there_is_capacity(self):
        self.start()
        t0 = time.time()
        status, _ = self._two_at_once("SLOW", "SLOW")
        self.assertEqual(status, 200)
        self.assertLess(time.time() - t0, 2.8)  # overlapped, not 2 x 1.5 s
        self.assertIn("--decode-concurrency 2", self.args_lines()[0])

    def test_request_that_does_not_fit_is_told_to_come_back_later(self):
        self.start()
        big = "SLOW " + "x" * 120000  # ~36k tokens: two of these exceed the context budget
        status, body = self._two_at_once(big, big)
        self.assertEqual(status, 429)
        self.assertEqual(body["error"]["code"], "server_busy")
        self.assertIn("try again", body["error"]["message"])
        self.assertEqual(self.chat("hello")[0], 200)  # free again afterwards

    def test_slot_limit_applies_even_to_small_requests(self):
        self.env["LLM_SERVER_MAX_CONCURRENT"] = "1"
        self.start()
        self.assertEqual(self._two_at_once("SLOW", "hello")[0], 429)

    def test_idle_model_is_restarted_to_release_the_prompt_cache(self):
        self.start()
        self.assertEqual(self.chat("BIGCACHE")[0], 200)
        self.wait_for(lambda: (self.status().get("prompt_cache_used_gib") or 0) >= 3, msg="cache seen")
        first_pids = set(self.pids())
        self.wait_for(lambda: len(set(self.pids()) - first_pids) == 1, timeout=30, msg="idle restart")
        self.wait_for(lambda: self.status()["state"] == "ready", msg="ready again")
        st = self.status()
        self.assertEqual(st["restarts"], 0)       # planned, not a crash
        self.assertEqual(st["safety"], 1.0)
        self.assertIsNone(st["prompt_cache_used_gib"])
        time.sleep(5)                               # empty cache: no restart loop
        self.assertEqual(len(set(self.pids()) - first_pids), 1)
        self.assertEqual(self.chat("hello")[0], 200)


class TestDashboardData(ProxyCase):
    extra_env = {"LLM_SERVER_SAMPLE_INTERVAL": "1"}

    def stats(self, rng="24h"):
        return json.loads(self.req("GET", f"/api/stats?range={rng}", timeout=10)[1])

    def test_every_outcome_is_recorded_and_streams_are_estimated(self):
        self.start()
        self.assertEqual(self.chat("hello")[0], 200)
        limit = mlx_profile.compute_profile(PROFILE["hw"], PROFILE["model"])["max_context_tokens"]
        self.assertEqual(self.chat("x" * int(limit * 4))[0], 400)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("POST", "/v1/chat/completions", body=json.dumps(
            {"model": "fake/model", "stream": True, "messages": [{"role": "user", "content": "STREAM"}]}))
        conn.getresponse().read()
        st = self.stats()
        k = st["kpis"]
        self.assertEqual((k["requests"], k["ok"], k["rejected"], k["errors"]), (3, 2, 1, 0))
        newest = st["recent"][0]  # the stream
        self.assertTrue(newest["stream"])
        self.assertTrue(newest["estimated"])   # the fake stream reports no usage: counted from chunks
        self.assertEqual(newest["completion"], 5)
        served = [r for r in st["recent"] if r["status"] == "ok" and not r["stream"]][0]
        self.assertEqual((served["prompt"], served["completion"]), (5, 1))  # real usage from the reply
        self.assertEqual(st["recent"][1]["status"], "rejected")

    def test_streams_record_reading_and_writing_time_server_and_caller(self):
        self.start()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("POST", "/v1/chat/completions", body=json.dumps(
            {"model": "fake/model", "stream": True, "messages": [{"role": "user", "content": "STREAM"}]}))
        conn.getresponse().read()
        self.assertEqual(self.chat("hello")[0], 200)
        st = self.stats()
        stream = [r for r in st["recent"] if r["stream"]][0]
        self.assertIsNotNone(stream["ttft_ms"])
        self.assertLess(stream["ttft_ms"], 1000)              # first chunk comes at once
        self.assertGreater(stream["decode_tps"], 2)           # 4 more chunks over ~1.2 s
        self.assertLess(stream["decode_tps"], 10)
        self.assertEqual((stream["backend"], stream["client"]), ("lm", "127.0.0.1"))
        plain = [r for r in st["recent"] if not r["stream"]][0]
        self.assertIsNone(plain["ttft_ms"])                   # can't split a non-streamed reply
        self.assertEqual(st["kpis"]["timed_requests"], 1)
        self.assertIsNotNone(st["kpis"]["decode_tps"])
        self.assertEqual(st["by_client"]["labels"], ["127.0.0.1"])
        self.assertIn("decode_tps", st["by_model"]["stats"][0])

    def test_crash_shows_up_as_events_and_a_counted_retry(self):
        self.start()
        self.assertEqual(self.chat("CRASH_ONCE please")[0], 200)
        self.wait_for(lambda: self.stats()["counts"]["ooms"] >= 1, msg="the crash event")
        st = self.stats()
        self.assertGreaterEqual(st["counts"]["restarts"], 1)
        self.assertGreaterEqual(st["kpis"]["retries"], 1)
        kinds = [e["kind"] for e in st["events"]]
        for wanted in ("start", "oom", "restart", "ready"):
            self.assertIn(wanted, kinds)

    def test_health_samples_include_model_memory_and_availability(self):
        self.start()
        self.wait_for(lambda: any(v for v in self.stats()["samples"]["footprint_gb"] if v)
                      and self.stats()["availability_pct"] is not None, timeout=25, msg="memory samples")
        st = self.stats()
        # right after start the first samples say "starting", so let the percentage settle before judging it
        self.wait_for(lambda: (self.stats()["availability_pct"] or 0) > 50, timeout=40, msg="availability to settle")
        st = self.stats()
        self.assertEqual(st["samples"]["gpu_limit_gb"], 25.0)
        self.assertEqual(self.status()["gpu_limit_gib"], 25.0)

    def test_ranges_and_dashboard_page(self):
        self.start()
        for rng, n in (("24h", 24), ("7d", 28), ("30d", 30)):
            self.assertEqual(len(self.stats(rng)["series"]["t"]), n)
        status, page = self.req("GET", "/dashboard")
        self.assertEqual(status, 200)
        self.assertIn(b"Local LLM Server", page)

    def test_dashboard_script_is_valid_javascript(self):
        import re
        import shutil
        node = shutil.which("node") or next((p for p in ("/opt/homebrew/opt/node@24/bin/node", "/opt/homebrew/bin/node")
                                              if os.path.exists(p)), None)
        if not node:
            self.skipTest("node not installed")
        for page in ("dashboard.html", "chat.html"):
            html = open(os.path.join(ROOT, page), encoding="utf-8").read()
            script = re.findall(r"<script>(.*?)</script>", html, re.S)[-1]
            path = os.path.join(self.tmp.name, page + ".js")
            open(path, "w").write(script)
            r = subprocess.run([node, "--check", path], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, page + ": " + r.stderr)

    def test_root_opens_the_chat_page_which_links_to_the_dashboard(self):
        self.start()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/")
        r = conn.getresponse()
        r.read()
        self.assertEqual((r.status, r.getheader("Location")), (302, "/chat"))
        status, body = self.req("GET", "/chat")
        self.assertEqual(status, 200)
        self.assertIn(b'href="/dashboard"', body)
        self.assertIn(b'href="/chat"', self.req("GET", "/dashboard")[1])


class TestLifecycle(ProxyCase):
    def test_orphaned_child_from_a_previous_proxy_is_replaced(self):
        orphan = subprocess.Popen([FAKE, "--model", "fake/model", "--port", str(self.up_port)],
                                  env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1)
        self.start()
        self.wait_for(lambda: orphan.poll() is not None, msg="orphan to be stopped")
        self.assertEqual(self.chat("hello")[0], 200)

    def test_manual_unload_is_respected_and_next_request_reloads(self):
        self.start()
        self.req("POST", "/admin/stop")
        time.sleep(2)
        st = self.status()
        self.assertEqual((st["state"], st["running"]), ("stopped", False))
        self.assertEqual(self.chat("hello")[0], 200)  # a request loads it again
        self.assertEqual(self.status()["state"], "ready")

    def test_scheduled_daily_check_reloads_an_unloaded_model(self):
        """The built-in daily reload (default 18:00 local). Here scheduled for the next minute; takes up to ~90 s."""
        import datetime
        target = datetime.datetime.now() + datetime.timedelta(minutes=1)
        self.env["LLM_SERVER_DAILY_LOAD_HOUR"] = str(target.hour)
        self.env["LLM_SERVER_DAILY_LOAD_MINUTE"] = str(target.minute)
        self.start()
        self.req("POST", "/admin/stop")  # user unloads the model
        self.assertEqual(self.status()["state"], "stopped")
        self.wait_for(lambda: self.status()["state"] == "ready", timeout=110, msg="the scheduled reload")
        log = open(os.path.join(self.tmp.name, "logs", "mlxserver-child.log")).read()
        self.assertIn("daily check: no model loaded", log)
        self.assertEqual(self.chat("hello")[0], 200)

    def test_sigterm_stops_the_child(self):
        self.start()
        pid = self.pids()[-1]
        self.proxy.send_signal(signal.SIGTERM)
        self.proxy.wait(timeout=30)
        self.wait_for(lambda: not self.alive(pid), timeout=10, msg="child to exit")


def png_data_url(width, height, padding=0):
    """A data URL whose PNG header says width x height, optionally followed by `padding` junk bytes
    (to make a 'big' image in bytes without being big in pixels)."""
    import base64
    import struct
    import zlib
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    chunk = struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF)
    data = b"\x89PNG\r\n\x1a\n" + chunk + os.urandom(padding)
    return "data:image/png;base64," + base64.b64encode(data).decode()


def image_message(text, url):
    return [{"role": "user", "content": [{"type": "text", "text": text},
                                         {"type": "image_url", "image_url": {"url": url}}]}]


VISION_PROFILE = json.dumps(dict(PROFILE, model=dict(PROFILE["model"], vision=True)))


class TestVision(ProxyCase):
    extra_env = {"LLM_SERVER_VISION_SERVER_BIN": FAKE_VLM, "LLM_SERVER_VISION_IDLE_SECONDS": "3",
                 "LLM_SERVER_PROFILE_JSON": VISION_PROFILE}

    def image_chat(self, text="what is this?", url=None, **extra):
        body = {"model": "fake/model", "messages": image_message(text, url or png_data_url(64, 64))}
        body.update(extra)
        status, data = self.req("POST", "/v1/chat/completions", body)
        return status, json.loads(data)

    def test_image_request_switches_to_vision_server_and_back_when_idle(self):
        self.start()
        self.assertEqual(self.chat("hello")[1]["choices"][0]["message"]["content"], "ok")
        self.assertEqual(self.status()["backend"], "lm")
        status, data = self.image_chat()
        self.assertEqual(status, 200, data)
        self.assertTrue(data["choices"][0]["message"]["content"].startswith("vlm images=1"))
        st = self.status()
        self.assertEqual(st["backend"], "vlm")
        line = self.args_lines()[-1]
        self.assertTrue(line.startswith("VLM "), line)
        self.assertIn("--max-pixels", line)
        self.assertIn("--enable-thinking", line)
        # text right after an image: served by the vision server, no reload in between
        self.assertTrue(self.chat("hello")[1]["choices"][0]["message"]["content"].startswith("vlm images=0"))
        # idle => back to the text server, as a planned reload (not a crash)
        self.wait_for(lambda: self.status()["backend"] == "lm" and self.status()["state"] == "ready",
                      timeout=30, msg="switch back to the text server")
        self.assertEqual(self.chat("hello")[1]["choices"][0]["message"]["content"], "ok")
        st = self.status()
        self.assertEqual(st["restarts"], 0)
        self.assertEqual(st["safety"], 1.0)

    def test_image_is_sized_by_pixels_not_by_base64_length(self):
        self.start()
        # ~2 MB of image bytes: as text this would be ~800k "tokens", far beyond the context limit
        status, data = self.image_chat(url=png_data_url(1920, 1080, padding=2 * 1024 * 1024))
        self.assertEqual(status, 200, data)
        self.assertTrue(data["choices"][0]["message"]["content"].startswith("vlm images=1"))

    def test_models_own_sampling_settings_are_sent_to_the_vision_server(self):
        d = os.path.join(self.tmp.name, "model")
        os.makedirs(d)
        json.dump({"do_sample": True, "temperature": 0.6, "top_p": 0.9}, open(os.path.join(d, "generation_config.json"), "w"))
        self.env["LLM_SERVER_DEFAULT_MODEL"] = d
        self.start()
        body = {"model": d, "messages": image_message("hi", png_data_url(32, 32))}
        self.assertIn("temp=0.6", json.loads(self.req("POST", "/v1/chat/completions", body)[1])["choices"][0]["message"]["content"])
        body["temperature"] = 0.2  # the client's own choice wins
        self.assertIn("temp=0.2", json.loads(self.req("POST", "/v1/chat/completions", body)[1])["choices"][0]["message"]["content"])

    def test_vision_server_that_cannot_start_gives_a_clear_error_and_text_keeps_working(self):
        self.env["FAKE_VLM_FAIL"] = "1"
        self.start()
        status, data = self.image_chat()
        self.assertEqual(status, 503, data)
        self.assertIn("image server", data["error"]["message"])
        self.wait_for(lambda: self.status()["state"] == "ready" and self.status()["backend"] == "lm",
                      timeout=30, msg="text server back")
        self.assertEqual(self.chat("hello")[1]["choices"][0]["message"]["content"], "ok")


class TestSpeculativeDecoding(ProxyCase):
    extra_env = {"LLM_SERVER_VISION_SERVER_BIN": FAKE_VLM, "LLM_SERVER_VISION_IDLE_SECONDS": "1",
                 "LLM_SERVER_PROFILE_JSON": VISION_PROFILE}

    def write_config(self, drafter_exists=True):
        d = os.path.join(self.tmp.name, "drafter")
        if drafter_exists:
            os.makedirs(d)
            json.dump({"model_type": "qwen3_5_mtp"}, open(os.path.join(d, "config.json"), "w"))
        cfg = os.path.join(self.tmp.name, "config.json")
        json.dump({"draft_models": {"fake/model": d}}, open(cfg, "w"))
        self.env["LLM_SERVER_CONFIG"] = cfg
        return d

    def test_model_with_a_drafter_runs_on_mlx_vlm_with_speculation_and_prefix_cache_and_stays_there(self):
        d = self.write_config()
        self.start()
        line = self.args_lines()[0]
        self.assertTrue(line.startswith("VLM "), line)
        self.assertIn(f"--draft-model {d} --draft-kind mtp", line)
        self.assertIn("--max-num-seqs 1", line)
        self.assertIn("APC=1", line)
        self.assertIn("TQT=3600", line)  # long prompts may take more than mlx_vlm's default 600 s
        st = self.status()
        self.assertEqual((st["backend"], st["speculative"]), ("vlm", True))
        self.assertTrue(self.chat("hello")[1]["choices"][0]["message"]["content"].startswith("vlm images=0"))
        status, data = self.req("POST", "/v1/chat/completions",
                                {"model": "fake/model", "messages": image_message("what?", png_data_url(32, 32))})
        self.assertTrue(json.loads(data)["choices"][0]["message"]["content"].startswith("vlm images=1"))
        self.wait_for(lambda: self.status().get("prompt_cache_used_gib") == 1.5, timeout=20, msg="prefix cache size")
        self.assertEqual(self.status()["prompt_cache_stats"]["reused_tokens"], 1234)
        time.sleep(4)  # well past vision_idle_seconds: no switch back to mlx_lm.server
        self.assertEqual(len(self.args_lines()), 1)
        self.assertEqual(self.status()["backend"], "vlm")

    def test_one_at_a_time_model_queues_callers_in_the_server_not_in_the_model_server(self):
        self.env.update({"LLM_SERVER_REJECT_WHEN_BUSY": "1", "LLM_SERVER_MAX_CONCURRENT": "2"})
        self.write_config()
        self.start()
        out = {}
        t = threading.Thread(target=lambda: out.__setitem__("a", self.chat("SLOW")[0]))
        t.start()
        self.wait_for(lambda: self.status()["in_flight"] == 1, msg="first request running")
        t2 = threading.Thread(target=lambda: out.__setitem__("b", self.chat("hello")[0]))
        t2.start()
        self.wait_for(lambda: self.status()["queued"] == 1, msg="second request waiting in the server's line")
        self.assertEqual(self.status()["in_flight"], 1)  # not handed to mlx_vlm while the first runs
        t.join(30)
        t2.join(30)
        self.assertEqual((out.get("a"), out.get("b")), (200, 200))  # waited, not rejected

    def info(self):
        return json.loads(self.req("GET", "/admin/info")[1])

    def test_drafter_mode_off_runs_the_model_without_drafter_two_at_a_time(self):
        self.env.update({"LLM_SERVER_DRAFTER_MODE": "off", "LLM_SERVER_MAX_CONCURRENT": "2", "LLM_SERVER_REJECT_WHEN_BUSY": "1"})
        self.write_config()
        self.start()
        line = self.args_lines()[0]
        self.assertTrue(line.startswith("VLM "), line)  # still mlx_vlm: keeps the prefix cache
        self.assertNotIn("--draft-model", line)
        self.assertIn("--max-num-seqs 2", line)
        self.assertIn("APC=1", line)
        info = self.info()
        self.assertEqual((info["single_stream"], info["serving_mode"], info["serving_modes"]), (False, "parallel", True))
        self.assertTrue(self.chat("hello")[1]["choices"][0]["message"]["content"].startswith("vlm"))

    def test_serving_mode_switches_at_runtime_once_nothing_is_running(self):
        self.env.update({"LLM_SERVER_MAX_CONCURRENT": "2", "LLM_SERVER_REJECT_WHEN_BUSY": "1"})
        self.write_config()
        self.start()
        out = {}
        t = threading.Thread(target=lambda: out.__setitem__("a", self.chat("SLOW")[0]))
        t.start()
        self.wait_for(lambda: self.status()["in_flight"] == 1, msg="request running")
        status, data = self.req("POST", "/admin/serving_mode", {"mode": "parallel"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["serving_mode_pending"], "parallel")
        self.assertEqual(len(self.args_lines()), 1)  # the running request is not cut off
        t.join(30)
        self.assertEqual(out["a"], 200)
        self.wait_for(lambda: len(self.args_lines()) == 2 and self.status()["state"] == "ready", timeout=30,
                      msg="restarted without the drafter")
        self.assertNotIn("--draft-model", self.args_lines()[1])
        self.assertIn("--max-num-seqs 2", self.args_lines()[1])
        self.assertEqual(self.info()["single_stream"], False)
        self.assertEqual(self.chat("hello")[0], 200)
        self.req("POST", "/admin/serving_mode", {"mode": "single"})
        self.wait_for(lambda: len(self.args_lines()) == 3 and self.status()["state"] == "ready", timeout=30,
                      msg="back with the drafter")
        self.assertIn("--draft-model", self.args_lines()[2])
        self.assertEqual(self.info()["serving_mode"], "single")
        self.assertEqual(self.req("POST", "/admin/serving_mode", {"mode": "bogus"})[0], 400)

    def test_serving_benchmark_measures_both_modes_and_puts_the_server_back(self):
        self.env.update({"LLM_SERVER_MAX_CONCURRENT": "2", "LLM_SERVER_REJECT_WHEN_BUSY": "1"})
        self.write_config()
        self.start()
        out = os.path.join(self.tmp.name, "bench.json")
        r = subprocess.run([PY, os.path.join(ROOT, "tools", "bench_serving.py"), "--url", f"http://127.0.0.1:{self.port}",
                            "--quick", "--out", out], capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        res = json.load(open(out))
        self.assertIn(res["recommendation"], ("single", "parallel", "auto"))
        self.assertEqual(set(res["parallel"]), {"alone-short", "alone-long", "pair", "burst4"})
        self.assertEqual(res["single"]["burst4"]["errors"], 0)
        self.assertEqual(self.info()["serving_mode"], "single")  # left as it was

    def test_missing_drafter_falls_back_to_plain_mlx_lm(self):
        self.write_config(drafter_exists=False)
        self.start()
        self.assertFalse(self.args_lines()[0].startswith("VLM "))
        st = self.status()
        self.assertEqual((st["backend"], st["speculative"]), ("lm", False))
        self.assertEqual(self.chat("hello")[1]["choices"][0]["message"]["content"], "ok")
        self.assertEqual(self.req("POST", "/admin/serving_mode", {"mode": "parallel"})[0], 409)


QWEN38_TEMPLATE = ("{%- set reasoning_effort = reasoning_effort|default('xhigh') %}"
                   "{%- if reasoning_effort not in ('xhigh', 'medium', 'low') %}{{ raise_exception('Unexpected "
                   "reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh (default), medium, and low.') }}"
                   "{%- endif %}")


class TestReasoningLevels(ProxyCase):
    extra_env = {"LLM_SERVER_VISION_SERVER_BIN": FAKE_VLM, "LLM_SERVER_PROFILE_JSON": VISION_PROFILE}

    def setUp(self):
        super().setUp()
        self.env["HF_HOME"] = os.path.join(self.tmp.name, "hf")
        snap = os.path.join(self.env["HF_HOME"], "hub", "models--fake--model", "snapshots", "x")
        os.makedirs(snap)
        open(os.path.join(snap, "chat_template.jinja"), "w").write(QWEN38_TEMPLATE)

    def send(self, **extra):
        body = {"model": "fake/model", "max_tokens": 4096, "messages": image_message("hi", png_data_url(32, 32))}
        body.update(extra)
        status, data = self.req("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, data)
        return [json.loads(x) for x in open(os.path.join(self.state_dir, "fake_bodies.jsonl"))][-1]

    def test_unsupported_levels_are_mapped_to_what_the_template_accepts(self):
        self.start()
        self.assertEqual(self.send(reasoning_effort="high")["reasoning_effort"], "xhigh")  # OpenCode's "high"
        self.assertEqual(self.send(reasoning_effort="minimal")["reasoning_effort"], "low")
        self.assertEqual(self.send(reasoning_effort="medium")["reasoning_effort"], "medium")  # supported: unchanged
        got = self.send(chat_template_kwargs={"reasoning_effort": "high"})
        self.assertEqual(got["chat_template_kwargs"]["reasoning_effort"], "xhigh")
        off = self.send(reasoning_effort="none")
        self.assertIsNone(off["reasoning_effort"])
        self.assertIs(off["enable_thinking"], False)
        ids = {m["id"]: m for m in json.loads(self.req("GET", "/v1/models")[1])["data"]}
        self.assertEqual(ids["fake/model"]["reasoning_efforts"], ["xhigh", "medium", "low"])
        # The same levels in the shapes other clients read (OpenRouter, Ollama / LM Studio)
        self.assertEqual(ids["fake/model"]["reasoning"]["supported_efforts"], ["xhigh", "medium", "low"])
        self.assertEqual(ids["fake/model"]["reasoning"]["default_effort"], "xhigh")
        self.assertIn("reasoning", ids["fake/model"]["supported_parameters"])
        self.assertIn("thinking", ids["fake/model"]["capabilities"])
        status, one = self.req("GET", "/v1/models/fake/model")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(one)["reasoning"]["supported_efforts"], ["xhigh", "medium", "low"])
        self.assertEqual(self.req("GET", "/v1/models/no/such")[0], 404)

    def test_a_new_template_brings_its_own_levels(self):
        # Another model (or a new download) with other levels is picked up without a restart.
        self.start()
        snap = os.path.join(self.env["HF_HOME"], "hub", "models--fake--model", "snapshots", "x")
        with open(os.path.join(snap, "chat_template.jinja"), "w") as f:
            f.write("{%- if reasoning_effort not in ('high', 'low', 'off') %}x{% endif %}")
        later = time.time() + 5
        os.utime(os.path.join(snap, "chat_template.jinja"), (later, later))
        ids = {m["id"]: m for m in json.loads(self.req("GET", "/v1/models")[1])["data"]}
        self.assertEqual(ids["fake/model"]["reasoning"]["supported_efforts"], ["high", "low", "none"])
        self.assertEqual(self.send(reasoning_effort="xhigh")["reasoning_effort"], "high")

    def test_a_level_turns_thinking_on(self):
        # "low" + enable_thinking=false makes templates like Qwen4's fail the request: the level wins.
        self.start()
        got = self.send(reasoning_effort="low", enable_thinking=False, chat_template_kwargs={"enable_thinking": False})
        self.assertEqual(got["reasoning_effort"], "low")
        self.assertIs(got["enable_thinking"], True)
        self.assertIs(got["chat_template_kwargs"]["enable_thinking"], True)
        # the dashboard's recent requests say which level each request ran with
        recent = json.loads(self.req("GET", "/api/stats")[1])["recent"]
        self.assertEqual(recent[0]["thinking"], "low")
        self.send()
        self.assertEqual(json.loads(self.req("GET", "/api/stats")[1])["recent"][0]["thinking"], "xhigh (default)")


class TestReplyBudget(ProxyCase):
    extra_env = {"LLM_SERVER_VISION_SERVER_BIN": FAKE_VLM, "LLM_SERVER_PROFILE_JSON": VISION_PROFILE}

    def bodies(self):
        try:
            return [json.loads(x) for x in open(os.path.join(self.state_dir, "fake_bodies.jsonl"))]
        except OSError:
            return []

    def send(self, max_tokens, **extra):
        body = {"model": "fake/model", "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": "You are an agent."}] + image_message("hi", png_data_url(32, 32))}
        body.update(extra)
        status, data = self.req("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, data)
        return self.bodies()[-1]

    def test_vision_server_gets_a_thinking_budget_and_the_model_a_length_note(self):
        self.start()
        got = self.send(8192)
        self.assertEqual((got["max_tokens"], got["thinking_budget"]), (8192, 6144))
        self.assertTrue(got["first"]["content"].startswith("You are an agent.\n\n[Reply budget:"))
        self.assertIn("about 8192 tokens", got["first"]["content"])
        # the client's own budget wins; tiny requests get neither
        self.assertEqual(self.send(8192, thinking_budget=100)["thinking_budget"], 100)
        tiny = self.send(50)
        self.assertIsNone(tiny["thinking_budget"])
        self.assertEqual(tiny["first"]["content"], "You are an agent.")

    def test_both_can_be_switched_off(self):
        self.env.update(LLM_SERVER_REPLY_BUDGET_HINT="0", LLM_SERVER_THINKING_BUDGET_PCT="0")
        self.start()
        got = self.send(8192)
        self.assertIsNone(got["thinking_budget"])
        self.assertEqual(got["first"]["content"], "You are an agent.")


def long_agent_conversation(steps, result_chars=2000):
    msgs = [{"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Fix the failing tests."}]
    for i in range(steps):
        msgs.append({"role": "assistant", "content": f"step {i}", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": f'{{"path": "f{i}.py"}}'}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "z" * result_chars})
    return msgs


class TestContextOverflow(ProxyCase):
    """Model on mlx_vlm with its prefix cache (APC). PROFILE gives about 45k tokens of context there."""
    extra_env = {"LLM_SERVER_VISION_SERVER_BIN": FAKE_VLM, "LLM_SERVER_PROFILE_JSON": VISION_PROFILE}

    def setUp(self):
        super().setUp()
        d = os.path.join(self.tmp.name, "drafter")
        os.makedirs(d)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({"model_type": "qwen3_5_mtp"}, f)
        cfg = os.path.join(self.tmp.name, "config.json")
        with open(cfg, "w") as f:
            json.dump({"draft_models": {"fake/model": d}}, f)
        self.env["LLM_SERVER_CONFIG"] = cfg

    def post(self, body):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        conn.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        data, headers = r.read(), dict(r.getheaders())
        conn.close()
        return r.status, data, headers

    def prompts(self):
        with open(os.path.join(self.state_dir, "fake_prompts.txt")) as f:
            return [int(x) for x in f.read().split()]

    def limit(self):
        return self.status()["max_context_tokens"]

    def stats(self):
        return json.loads(self.req("GET", "/api/stats?range=24h", timeout=10)[1])

    def test_context_window_is_advertised_and_follows_the_prefix_cache_rule(self):
        self.start()
        limit = self.limit()
        self.assertLess(limit, mlx_profile.compute_profile(PROFILE["hw"], PROFILE["model"])["max_context_tokens"])
        models = json.loads(self.req("GET", "/v1/models")[1])["data"]
        entry = next(m for m in models if m["id"] == "fake/model")
        self.assertEqual((entry["context_length"], entry["max_model_len"]), (limit, limit))

    def test_conversation_is_kept_short_enough_for_the_prefix_cache_to_reuse_it(self):
        self.start()
        reuse = self.status()["reuse_context_tokens"]
        self.assertLess(reuse, self.limit())
        msgs = long_agent_conversation(int(reuse * 1.3 / 650))  # past the reuse limit, far below the context limit
        status, data, headers = self.post({"model": "fake/model", "messages": msgs})
        self.assertEqual(status, 200, data)
        self.assertIn("X-Context-Compacted", headers)
        self.assertLess(self.prompts()[-1] / 3.3, reuse)

    def test_conversation_near_the_limit_is_compacted_before_the_model_sees_it(self):
        self.start()
        limit = self.limit()
        msgs = long_agent_conversation(int(limit * 0.95 / 650))
        status, data, headers = self.post({"model": "fake/model", "messages": msgs})
        self.assertEqual(status, 200, data)
        self.assertIn("X-Context-Compacted", headers)
        self.assertEqual(int(headers["X-Context-Limit"]), limit)
        self.assertLess(self.prompts()[-1], len(json.dumps(msgs)) * 0.7)
        self.wait_for(lambda: any("compacted" in (e.get("text") or "") for e in self.stats()["events"]),
                      msg="compaction event on the dashboard")

    def test_memory_refusal_mid_stream_is_compacted_and_retried_on_the_same_stream(self):
        self.env["FAKE_VLM_MAX_PROMPT_CHARS"] = "60000"
        self.env["LLM_SERVER_COMPACT_FOR_CACHE"] = "0"  # else it is compacted before the model sees it
        self.start()
        msgs = long_agent_conversation(40)  # ~90k characters: under our limit, over the fake's memory
        status, data, headers = self.post({"model": "fake/model", "messages": msgs, "stream": True})
        self.assertEqual(status, 200)
        text = data.decode()
        self.assertIn("vlm streamed", text)
        self.assertNotIn("APC", text)                 # the refusal never reached the client
        self.assertTrue(text.rstrip().endswith("data: [DONE]"))
        self.assertEqual(len(self.prompts()), 3)      # canary + refused + retried
        self.assertLess(self.prompts()[-1], 60000)
        self.assertLess(self.limit(), len(json.dumps(msgs)) / 3.3)  # learned: lower limit until restart
        self.assertEqual(len(self.args_lines()), 1)  # no restart

    def test_refusal_without_auto_compact_tells_the_client_to_compact(self):
        self.env["FAKE_VLM_MAX_PROMPT_CHARS"] = "60000"
        self.env["LLM_SERVER_AUTO_COMPACT"] = "0"
        self.start()
        msgs = long_agent_conversation(40)
        # Refused mid-stream: the open stream ends with a context_length_exceeded event.
        status, data, _ = self.post({"model": "fake/model", "messages": msgs, "stream": True})
        self.assertIn('"code": "context_length_exceeded"', data.decode())
        self.assertNotIn("APC", data.decode())
        self.assertTrue(data.decode().rstrip().endswith("data: [DONE]"))
        # The lowered limit now refuses it up front, as a plain 400.
        status, data, _ = self.post({"model": "fake/model", "messages": msgs})
        self.assertEqual(status, 400, data)
        err = json.loads(data)["error"]
        self.assertEqual(err["code"], "context_length_exceeded")
        self.assertIn("maximum context length", err["message"])


    def test_gpu_out_of_memory_restarts_the_model_then_compacts_and_retries(self):
        self.env["FAKE_VLM_MAX_PROMPT_CHARS"] = "60000"
        self.env["FAKE_VLM_METAL_OOM"] = "1"
        self.env["LLM_SERVER_COMPACT_FOR_CACHE"] = "0"
        self.start()
        msgs = long_agent_conversation(40)
        status, data, headers = self.post({"model": "fake/model", "messages": msgs})
        self.assertEqual(status, 200, data)                 # not a 500: shortened and answered
        self.assertNotIn(b"METAL", data)
        self.assertIn("X-Context-Compacted", headers)
        self.assertLess(self.prompts()[-1], 60000)
        self.assertEqual(len(self.args_lines()), 2)         # a fresh model server before the retry
        limit = self.limit()
        self.assertLess(limit, len(json.dumps(msgs)) / 3.3)  # the lower limit survived that restart
        events = " ".join(e.get("text") or "" for e in self.stats()["events"])
        self.assertIn("GPU ran out of memory", events)
        self.assertEqual(self.status()["restarts"], 0)       # not counted as a crash

    def test_gpu_out_of_memory_without_auto_compact_is_a_context_length_error(self):
        self.env["FAKE_VLM_MAX_PROMPT_CHARS"] = "60000"
        self.env["FAKE_VLM_METAL_OOM"] = "1"
        self.env["LLM_SERVER_AUTO_COMPACT"] = "0"
        self.start()
        status, data, _ = self.post({"model": "fake/model", "messages": long_agent_conversation(40)})
        self.assertEqual(status, 400, data)
        self.assertEqual(json.loads(data)["error"]["code"], "context_length_exceeded")
        self.wait_for(lambda: self.status()["state"] == "ready", timeout=30, msg="model back after the restart")
        status, data, _ = self.post({"model": "fake/model", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200, data)


class TestModelsOnlyMlxVlmCanLoad(ProxyCase):
    """A model whose architecture the installed mlx-lm lacks (e.g. qwen4_moe on mlx-lm 0.32) runs on mlx_vlm."""
    extra_env = {"LLM_SERVER_VISION_SERVER_BIN": FAKE_VLM, "LLM_SERVER_VISION_IDLE_SECONDS": "1"}

    def setUp(self):
        super().setUp()
        # A stand-in for mlx-lm's Python: answers the architecture question like the real one would.
        py = os.path.join(self.tmp.name, "mlx_python")
        with open(py, "w") as f:
            f.write("#!/bin/sh\necho '{\"types\": [\"llama\", \"qwen3_5\"], \"remap\": {\"mistral\": \"llama\"}}'\n")
        os.chmod(py, 0o755)
        self.env["LLM_SERVER_MLX_PYTHON"] = py

    def model_dir(self, name, model_type):
        d = os.path.join(self.tmp.name, name)
        os.makedirs(d)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({"model_type": model_type}, f)
        return d

    def test_unknown_architecture_goes_to_mlx_vlm_and_stays_there(self):
        d = self.model_dir("new-arch", "qwen4_moe")
        self.env["LLM_SERVER_DEFAULT_MODEL"] = d
        self.start()
        self.assertEqual(self.status()["backend"], "vlm")
        status, data = self.req("POST", "/v1/chat/completions", {"model": d, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200, data)
        self.assertTrue(json.loads(data)["choices"][0]["message"]["content"].startswith("vlm"))
        time.sleep(3)  # past vision_idle_seconds: it must not be switched to mlx_lm, which can't load it
        self.assertEqual(self.status()["backend"], "vlm")
        self.assertEqual(len(self.args_lines()), 1)

    def test_known_architecture_still_uses_mlx_lm(self):
        d = self.model_dir("old-arch", "mistral")  # remapped to llama, which mlx-lm has
        self.env["LLM_SERVER_DEFAULT_MODEL"] = d
        self.start()
        self.assertEqual(self.status()["backend"], "lm")


class TestImagesWithoutVision(ProxyCase):
    def test_image_for_a_text_only_model_is_rejected_clearly(self):
        self.start()
        body = {"model": "fake/model", "messages": image_message("hi", png_data_url(32, 32))}
        status, data = self.req("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(data)["error"]["code"], "images_not_supported")
        self.assertEqual(self.chat("hello")[0], 200)


FAKE_DOWNLOADER = os.path.join(HERE, "fake_downloader.py")
os.chmod(FAKE_DOWNLOADER, 0o755)


class TestModelManagement(ProxyCase):
    extra_env = {"LLM_SERVER_DOWNLOADER": FAKE_DOWNLOADER, "LLM_SERVER_HF_API": "",
                 "LLM_SERVER_IDLE_SWITCH_SECONDS": "0", "LLM_SERVER_REQUIRE_DOWNLOADED": "1"}

    def setUp(self):
        super().setUp()
        self.env["HF_HOME"] = os.path.join(self.tmp.name, "hf")

    def admin(self, action, model):
        status, data = self.req("POST", f"/admin/models/{action}", {"model": model})
        return status, json.loads(data)

    def models(self):
        return json.loads(self.req("GET", "/admin/models")[1])

    def entry(self, repo):
        return next((m for m in self.models()["models"] if m["id"] == repo), None)

    def download(self, repo):
        self.assertEqual(self.admin("download", repo)[0], 200)
        self.wait_for(lambda: (self.entry(repo) or {}).get("download", {}).get("state") in ("done", "error"),
                      msg=f"download of {repo}")
        return self.entry(repo)

    def loaded_model_args(self):
        line = self.args_lines()[-1].split()
        return line[line.index("--model") + 1]

    def test_request_without_a_model_uses_the_default_which_can_be_changed(self):
        self.start()
        status, _ = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        self.assertEqual(self.loaded_model_args(), "fake/model")
        m = self.download("acme/Tiny-4bit")
        self.assertTrue(m["downloaded"])
        self.assertEqual(self.admin("default", "acme/Tiny-4bit")[0], 200)
        self.assertEqual(self.models()["default"], "acme/Tiny-4bit")
        status, _ = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        self.assertEqual(self.loaded_model_args(), "acme/Tiny-4bit")
        self.assertTrue(json.load(open(os.path.join(self.data_dir, "models.json")))["default"] == "acme/Tiny-4bit")

    def test_disabled_model_is_refused_and_hidden_but_default_cannot_be_disabled(self):
        self.start()
        self.download("acme/Old-4bit")
        self.assertEqual(self.admin("disable", "acme/Old-4bit")[0], 200)
        status, data = self.chat("hi", model="acme/Old-4bit")
        self.assertEqual(status, 404)
        self.assertEqual(data["error"]["code"], "model_disabled")
        ids = [m["id"] for m in json.loads(self.req("GET", "/v1/models")[1])["data"]]
        self.assertNotIn("acme/Old-4bit", ids)
        self.assertFalse(self.entry("acme/Old-4bit")["enabled"])
        status, data = self.admin("disable", "fake/model")
        self.assertEqual(status, 400)
        self.assertIn("default", data["error"])
        self.assertEqual(self.admin("enable", "acme/Old-4bit")[0], 200)
        self.assertEqual(self.chat("hi", model="acme/Old-4bit")[0], 200)

    def test_bad_names_failed_downloads_and_non_mlx_repos_are_reported(self):
        self.start()
        self.assertEqual(self.admin("download", "not a repo")[0], 400)
        self.assertEqual(self.download("acme/missing-model")["download"]["state"], "error")
        bad = self.download("acme/notmlx-model")
        self.assertEqual(bad["download"]["state"], "error")
        self.assertIn("MLX can't load", bad["download"]["error"])
        self.assertEqual(self.admin("default", "acme/missing-model")[0], 400)  # not downloaded

    def test_delete_frees_the_files_but_not_for_the_loaded_or_default_model(self):
        self.start()
        self.download("acme/Spare-4bit")
        self.assertEqual(self.admin("delete", "acme/Spare-4bit")[0], 200)
        self.assertIsNone(self.entry("acme/Spare-4bit"))
        self.assertEqual(self.admin("delete", "fake/model")[0], 400)

    def test_models_that_are_not_downloaded_are_refused_instead_of_silently_downloaded(self):
        self.start()
        status, data = self.chat("hi", model="acme/NotHere-4bit")
        self.assertEqual(status, 404)
        self.assertEqual(data["error"]["code"], "model_not_downloaded")
        self.assertEqual(len(self.args_lines()), 1)  # no model server was started for it
        # a half-finished download (index lists 2 shards, 1 present) is "partial", not usable
        snap = os.path.join(self.env["HF_HOME"], "hub", "models--acme--Half-4bit", "snapshots", "x")
        os.makedirs(snap)
        json.dump({}, open(os.path.join(snap, "config.json"), "w"))
        json.dump({"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}},
                  open(os.path.join(snap, "model.safetensors.index.json"), "w"))
        open(os.path.join(snap, "model-1.safetensors"), "wb").write(b"\0" * 10)
        half = self.entry("acme/Half-4bit")
        self.assertEqual((half["downloaded"], half["partial"], half["missing_files"]), (False, True, 1))
        self.assertEqual(self.chat("hi", model="acme/Half-4bit")[0], 404)
        status, data = self.req("POST", "/admin/load", {"model": "acme/Half-4bit"})
        self.assertEqual(status, 409)

    def test_info_endpoint_lists_what_this_machine_can_serve(self):
        self.env["LLM_SERVER_NAME"] = "m5-test"
        self.start()
        self.download("acme/Info-4bit")
        self.download("acme/Hidden-4bit")
        self.assertEqual(self.admin("disable", "acme/Hidden-4bit")[0], 200)
        info = json.loads(self.req("GET", "/admin/info")[1])
        self.assertEqual((info["server"], info["name"], info["state"]), ("LocalLLMServer", "m5-test", "ready"))
        ids = [m["id"] for m in info["models"]]
        self.assertIn("acme/Info-4bit", ids)
        self.assertNotIn("acme/Hidden-4bit", ids)   # disabled models are not offered
        self.assertEqual(info["loaded"], "fake/model")

    def test_vision_capable_models_are_flagged(self):
        self.start()
        self.assertTrue(self.download("acme/Qwen-VL-4bit")["vision"])


class TestFailedStarts(ProxyCase):
    def oom_server(self):
        path = os.path.join(self.tmp.name, "oom_server")
        with open(path, "w") as f:
            f.write("#!/bin/sh\necho 'RuntimeError: [METAL] Command buffer execution failed: Insufficient Memory "
                    "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)' >&2\nexit 1\n")
        os.chmod(path, 0o755)
        return path

    def test_failed_starts_for_lack_of_memory_back_off_and_reduce_limits(self):
        self.env["LLM_SERVER_SERVER_BIN"] = self.oom_server()
        self.start(wait_ready=False)
        adaptive = os.path.join(self.data_dir, "adaptive.json")

        def degraded():
            try:
                return json.load(open(adaptive))["safety"] < 1.0
            except (OSError, ValueError, KeyError):
                return False
        self.wait_for(degraded, timeout=40, msg="limits to be reduced after repeated failed starts")
        self.assertEqual(self.status()["state"] in ("stopped", "starting"), True)
        # and the proxy itself is still up and answering with a clear error, not hanging
        self.assertEqual(self.req("GET", "/admin/health", timeout=5)[0], 503)

    def test_failed_starts_for_other_reasons_keep_the_limits(self):
        self.env["LLM_SERVER_SERVER_BIN"] = "/usr/bin/false"  # e.g. an option the model doesn't support
        self.start(wait_ready=False)
        def events():
            try:
                return " ".join(e.get("text") or "" for e in json.loads(self.req("GET", "/api/stats?range=24h")[1])["events"])
            except OSError:
                return ""  # not listening yet
        self.wait_for(lambda: "not a memory problem" in events(), timeout=40, msg="a clear event")
        adaptive = os.path.join(self.data_dir, "adaptive.json")
        safety = json.load(open(adaptive))["safety"] if os.path.exists(adaptive) else 1.0
        self.assertEqual(safety, 1.0)


class TestCompanionModel(ProxyCase):
    """A small model kept loaded beside the main one, on its own server."""

    def setUp(self):
        super().setUp()
        self.comp_port = free_port()
        self.env.update({"LLM_SERVER_COMPANION_MODELS": "fake/tiny",
                         "LLM_SERVER_COMPANION_BASE_PORT": str(self.comp_port)})

    def comp_ready(self):
        try:
            info = json.loads(self.req("GET", "/admin/info", timeout=3)[1])
        except OSError:
            return False
        return "fake/tiny" in info.get("resident", [])

    def test_companion_answers_while_main_model_is_busy_and_is_listed_as_resident(self):
        self.start()
        self.wait_for(self.comp_ready, msg="companion ready")
        info = json.loads(self.req("GET", "/admin/info")[1])
        tiny = [m for m in info["models"] if m["id"] == "fake/tiny"]
        self.assertTrue(tiny and tiny[0]["resident"])
        self.assertTrue(any(f"--port {self.comp_port}" in line for line in self.args_lines()))
        # main model busy with a slow request; the companion still answers right away
        slow = threading.Thread(target=self.chat, args=("SLOW",))
        slow.start()
        time.sleep(0.2)
        t0 = time.time()
        status, body = self.chat("hi", model="fake/tiny")
        self.assertEqual(status, 200, body)
        self.assertLess(time.time() - t0, 1.2)
        slow.join()
        self.assertEqual(self.status()["current_model"], "fake/model")  # no model switch happened
        ids = [m["id"] for m in json.loads(self.req("GET", "/v1/models")[1])["data"]]
        self.assertIn("fake/tiny", ids)

    def test_companion_is_restarted_if_it_dies(self):
        self.start()
        self.wait_for(self.comp_ready, msg="companion ready")
        comp = [c for c in self.status()["companions"] if c["id"] == "fake/tiny"][0]
        self.assertEqual(comp["state"], "ready")
        out = subprocess.run(["lsof", "-ti", f"tcp:{self.comp_port}", "-sTCP:LISTEN"], capture_output=True, text=True)
        for pid in out.stdout.split():
            os.kill(int(pid), signal.SIGKILL)
        self.wait_for(lambda: [c for c in self.status()["companions"]][0]["restarts"] >= 1, msg="restart noticed")
        self.wait_for(self.comp_ready, msg="companion ready again")
        self.assertEqual(self.chat("hi", model="fake/tiny")[0], 200)


class TestTranslationCompanion(ProxyCase):
    """A TranslateGemma-style companion: plain chat requests are rewritten to the model's own prompt."""

    def setUp(self):
        super().setUp()
        self.comp_port = free_port()
        self.tg = os.path.join(self.tmp.name, "translategemma-fake")
        os.makedirs(self.tg)
        with open(os.path.join(self.tg, "chat_template.jinja"), "w") as f:
            f.write("{{ messages[0]['content'][0]['source_lang_code'] }}")
        self.env.update({"LLM_SERVER_COMPANION_MODELS": self.tg, "LLM_SERVER_COMPANION_BASE_PORT": str(self.comp_port)})

    def test_plain_request_becomes_a_translation_prompt(self):
        self.start()
        self.wait_for(lambda: self.tg in json.loads(self.req("GET", "/admin/info", timeout=3)[1]).get("resident", []),
                      msg="translator ready")
        self.assertTrue(any("--chat-template" in line and self.tg in line for line in self.args_lines()))
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("POST", "/v1/chat/completions", body=json.dumps(
            {"model": self.tg, "messages": [{"role": "user", "content": "Hyvää huomenta ECHO_PROMPT"}]}),
            headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        body = json.loads(r.read())
        self.assertEqual(r.status, 200, body)
        self.assertEqual((r.getheader("X-Translate-Source"), r.getheader("X-Translate-Target")), ("fi", "en"))
        prompt = body["choices"][0]["message"]["content"]
        self.assertTrue(prompt.startswith("You are a professional Finnish (fi) to English (en) translator."), prompt)
        status, data = self.req("POST", "/v1/chat/completions", {"model": self.tg, "messages": []})
        self.assertEqual(status, 400)
        comp = self.status()["companions"][0]
        self.assertTrue(comp["translator"])


class TestTranslatorAsMainModel(ProxyCase):
    """A translation model that may push out the main model at once, and the way back to the default."""

    def setUp(self):
        super().setUp()
        self.tg = os.path.join(self.tmp.name, "translategemma-fake")
        os.makedirs(self.tg)
        with open(os.path.join(self.tg, "chat_template.jinja"), "w") as f:
            f.write("{{ messages[0]['content'][0]['source_lang_code'] }}")
        self.env.update({"LLM_SERVER_EAGER_SWITCH_MODELS": self.tg, "LLM_SERVER_RETURN_TO_DEFAULT_SECONDS": "2",
                         "LLM_SERVER_IDLE_SWITCH_SECONDS": "300"})

    def test_translation_switches_right_away_then_the_default_comes_back(self):
        self.start()
        self.assertEqual(self.chat("hello")[0], 200)  # the default model was just used
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        conn.request("POST", "/v1/chat/completions", body=json.dumps(
            {"model": self.tg, "messages": [{"role": "user", "content": "Translate to Urdu: Good night ECHO_PROMPT"}]}),
            headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        body = json.loads(r.read())
        self.assertEqual(r.status, 200, body)  # no 5-minute idle wait for an eager model
        self.assertEqual((r.getheader("X-Translate-Source"), r.getheader("X-Translate-Target")), ("en", "ur"))
        prompt = body["choices"][0]["message"]["content"]
        self.assertTrue(prompt.startswith("You are a professional English (en) to Urdu (ur) translator."), prompt)
        self.assertNotIn("reply", prompt.lower().split("translator.")[0])  # no reply-length system note mixed in
        self.assertTrue(any("--chat-template" in line and self.tg in line for line in self.args_lines()))
        self.assertEqual(self.status()["current_model"], self.tg)
        self.wait_for(lambda: self.status()["current_model"] == "fake/model" and self.status()["state"] == "ready",
                      timeout=30, msg="back to the default model")
        # a non-eager model still has to wait for the idle time
        status, data = self.chat("hi", model="other/model")
        self.assertEqual(status, 409, data)


if __name__ == "__main__":
    unittest.main()


class TestRuntimeUpdates(ProxyCase):
    """mlx-lm / mlx-vlm updates: installed side by side, switched to, checked, rolled back when the check fails."""

    def setUp(self):
        super().setUp()
        # A fake PyPI that knows one newer release of each package
        class Pypi(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = json.dumps({"info": {"version": "9.9.9"}, "releases": {"9.9.9": [{}]}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        self.pypi = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Pypi)
        threading.Thread(target=self.pypi.serve_forever, daemon=True).start()
        self.cfg_path = os.path.join(self.tmp.name, "config.json")
        with open(self.cfg_path, "w") as f:  # the binaries come from config.json, which an update may change
            json.dump({"server_bin": FAKE, "vision_server_bin": FAKE_VLM}, f)
        del self.env["LLM_SERVER_SERVER_BIN"]
        self.env.update({"LLM_SERVER_CONFIG": self.cfg_path, "LLM_SERVER_UV_BIN": FAKE_UV,
                         "LLM_SERVER_PYPI_URL": f"http://127.0.0.1:{self.pypi.server_address[1]}/{{package}}/json",
                         "LLM_SERVER_RUNTIME_VERIFY_SECONDS": "40"})
        del self.env["LLM_SERVER_RUNTIME_UPDATES"]

    def tearDown(self):
        self.pypi.shutdown()
        super().tearDown()

    def runtime(self):
        return json.loads(self.req("GET", "/admin/runtime", timeout=10)[1])

    def config(self):
        with open(self.cfg_path) as f:
            return json.load(f)

    def wait_for_history(self, timeout=90):
        end = time.time() + timeout
        while time.time() < end:
            try:
                rt = self.runtime()
                if rt["history"] and not rt["running"] and not rt["pending"]:
                    return rt
            except (OSError, ValueError, http.client.HTTPException):
                pass  # restarting
            time.sleep(0.5)
        self.fail("the update never finished")

    def test_one_click_update_installs_side_by_side_switches_and_keeps_serving(self):
        self.start()
        rt = self.runtime()
        self.assertEqual(rt["mode"], "notify")
        status, data = self.req("POST", "/admin/runtime/check", {})
        self.assertEqual(status, 200, data)
        self.assertTrue(all(p["update"] and p["latest"] == "9.9.9" for p in json.loads(data)["packages"]))
        status, data = self.req("POST", "/admin/runtime/update", {})
        self.assertEqual(status, 200, data)
        rt = self.wait_for_history()
        self.assertEqual(rt["history"][0]["result"], "ok", rt)
        self.assertEqual({p["name"]: p["version"] for p in rt["packages"]}, {"mlx-lm": "9.9.9", "mlx-vlm": "9.9.9"})
        runtimes = os.path.join(self.data_dir, "runtimes")
        self.assertEqual(self.config()["server_bin"], os.path.join(runtimes, "mlx-lm-9.9.9", "bin", "mlx_lm.server"))
        self.wait_ready()
        self.assertEqual(self.chat("hello")[1]["choices"][0]["message"]["content"], "ok")
        # nothing new to do now
        self.req("POST", "/admin/runtime/check", {})
        self.assertFalse(any(p["update"] for p in self.runtime()["packages"]))

    def test_update_that_breaks_the_model_is_rolled_back_by_itself(self):
        self.env["FAKE_UV_BROKEN"] = "9.9.9"
        self.start()
        self.assertEqual(self.req("POST", "/admin/runtime/update", {})[0], 200)
        rt = self.wait_for_history(timeout=120)
        self.assertEqual(rt["history"][0]["result"], "rolled back", rt)
        self.assertEqual(self.config()["server_bin"], FAKE)  # back to what config.json said before
        self.assertIn("9.9.9", next(p for p in rt["packages"] if p["name"] == "mlx-lm")["failed"])
        self.wait_ready(timeout=60)
        self.assertEqual(self.chat("hello")[1]["choices"][0]["message"]["content"], "ok")

    def test_failed_install_changes_nothing(self):
        self.env["FAKE_UV_FAIL"] = "1"
        self.start()
        self.assertEqual(self.req("POST", "/admin/runtime/update", {})[0], 200)
        rt = self.wait_for_history()
        self.assertEqual(rt["history"][0]["result"], "failed")
        self.assertEqual(self.config(), {"server_bin": FAKE, "vision_server_bin": FAKE_VLM})
        self.assertEqual(self.chat("hello")[1]["choices"][0]["message"]["content"], "ok")

    def test_mode_is_saved_and_applies_without_a_restart(self):
        self.start()
        status, data = self.req("POST", "/admin/runtime/mode", {"mode": "auto"})
        self.assertEqual(status, 200, data)
        self.assertEqual(self.runtime()["mode"], "auto")
        self.assertEqual(self.config()["runtime_updates"], "auto")
        settings = json.loads(self.req("GET", "/admin/settings")[1])
        self.assertFalse(settings["restart_needed"])
        self.assertEqual(self.req("POST", "/admin/runtime/mode", {"mode": "sometimes"})[0], 400)


class TestUninstall(ProxyCase):
    """The dashboard's Uninstall: in a fake home folder with a fake launchctl, so the real service is never touched."""

    def setUp(self):
        super().setUp()
        t = self.tmp.name
        fake_bin = os.path.join(t, "fakebin")
        os.makedirs(fake_bin)
        self.calls = os.path.join(t, "calls.txt")
        with open(os.path.join(fake_bin, "launchctl"), "w") as f:
            f.write(f'#!/bin/sh\necho "launchctl $*" >> "{self.calls}"\n')
        os.chmod(os.path.join(fake_bin, "launchctl"), 0o755)
        self.plist = os.path.join(t, "Library", "LaunchAgents", "com.localllm.test.plist")
        os.makedirs(os.path.dirname(self.plist))
        open(self.plist, "w").close()
        self.env.update({"HOME": t, "PATH": fake_bin + ":" + self.env.get("PATH", "/usr/bin:/bin"),
                         "LLM_SERVER_LAUNCHD_LABEL": "com.localllm.test", "HF_HOME": os.path.join(t, "hf")})

    def test_needs_confirmation_then_removes_the_chosen_items_and_stops(self):
        self.start()
        items = {i["key"] for i in json.loads(self.req("GET", "/admin/uninstall")[1])["items"]}
        self.assertEqual(items, {"service", "data", "logs", "models", "tools", "folder"})
        self.assertEqual(self.req("POST", "/admin/uninstall", {"items": ["data"]})[0], 400)  # no confirmation
        self.assertTrue(os.path.isdir(self.data_dir))
        status, data = self.req("POST", "/admin/uninstall", {"items": ["data", "logs"], "confirm": "UNINSTALL"})
        self.assertEqual(status, 200, data)
        self.proxy.wait(timeout=30)  # the server stopped
        end = time.time() + 20
        while time.time() < end and os.path.exists(self.data_dir):
            time.sleep(0.2)
        self.assertFalse(os.path.exists(self.data_dir))
        self.assertFalse(os.path.exists(self.plist))
        self.assertIn("bootout gui/", open(self.calls).read())
        self.assertTrue(os.path.exists(os.path.join(ROOT, "server.py")))  # the program folder was not chosen


class TestServerUpdate(ProxyCase):
    """Updating the server's own files from a .zip: works, keeps config.json, and a broken version is undone."""

    def setUp(self):
        super().setUp()
        t = self.tmp.name
        self.root = os.path.join(t, "app")  # an update rewrites the program folder: never the real one
        shutil.copytree(ROOT, self.root, ignore=shutil.ignore_patterns("__pycache__", ".git", "*.pyc"))
        with open(os.path.join(self.root, "config.json"), "w") as f:
            json.dump({"name": "keep-me"}, f)
        fake_bin = os.path.join(t, "fakebin")
        os.makedirs(fake_bin)
        with open(os.path.join(fake_bin, "launchctl"), "w") as f:
            f.write("#!/bin/sh\nexit 1\n")  # "not loaded": the guard restarts the server itself
        os.chmod(os.path.join(fake_bin, "launchctl"), 0o755)
        self.env.update({"PATH": fake_bin + ":" + self.env.get("PATH", "/usr/bin:/bin"),
                         "LLM_SERVER_CONFIG": os.path.join(self.root, "config.json"),
                         "LLM_SERVER_LAUNCHD_LABEL": "com.localllm.test", "LLM_SERVER_RUNTIME_VERIFY_SECONDS": "8"})

    def tearDown(self):
        # a server the guard started again is not self.proxy: stop whatever listens on our port
        out = subprocess.run(["lsof", "-t", f"-iTCP:{self.port}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout
        for pid in out.split():
            try:
                os.kill(int(pid), signal.SIGTERM)
            except OSError:
                pass
        super().tearDown()

    def make_zip(self, version, break_it=False):
        src = os.path.join(self.tmp.name, "new", "LocalLLMServer-main")
        shutil.copytree(self.root, src, ignore=shutil.ignore_patterns("__pycache__", "config.json"))
        path = os.path.join(src, "server.py")
        text = open(path).read()
        text = re.sub(r'^VERSION = "[^"]+"', f'VERSION = "{version}"', text, flags=re.M)
        if break_it:
            text = text.replace('if __name__ == "__main__":', 'if __name__ == "__main__":\n    raise SystemExit("broken release")', 1)
        with open(path, "w") as f:
            f.write(text)
        with open(os.path.join(src, "NEW_FILE.md"), "w") as f:
            f.write("new")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for r, _d, files in os.walk(os.path.dirname(src)):
                for name in files:
                    full = os.path.join(r, name)
                    z.write(full, os.path.relpath(full, os.path.dirname(src)))
        return buf.getvalue()

    def upload(self, data):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        conn.request("POST", "/admin/server/upload", body=data, headers={"Content-Type": "application/zip"})
        r = conn.getresponse()
        body = r.read()
        conn.close()
        return r.status, body

    def info(self):
        return json.loads(self.req("GET", "/admin/info", timeout=5)[1])

    def wait_version(self, version, timeout=60):
        end = time.time() + timeout
        while time.time() < end:
            try:
                st = json.loads(self.req("GET", "/admin/server", timeout=5)[1])
                if self.info()["version"] == version and not st["pending"] and not st["running"]:
                    return st
            except (OSError, ValueError, http.client.HTTPException):
                pass
            time.sleep(0.5)
        self.fail(f"never came back as {version}")

    def test_upload_updates_the_files_keeps_config_and_restarts(self):
        self.start()
        old = self.info()["version"]
        status, data = self.upload(self.make_zip("9.9.9"))
        self.assertEqual(status, 200, data)
        st = self.wait_version("9.9.9")
        self.assertEqual(st["history"][0]["result"], "ok", st)
        self.assertEqual(st["history"][0]["versions"], [old, "9.9.9"])
        self.assertEqual(json.load(open(os.path.join(self.root, "config.json"))), {"name": "keep-me"})
        self.assertTrue(os.path.exists(os.path.join(self.root, "NEW_FILE.md")))
        self.assertEqual(self.chat("hello")[1]["choices"][0]["message"]["content"], "ok")

    def test_a_version_that_cannot_start_is_restored_by_the_guard(self):
        self.start()
        old = self.info()["version"]
        status, data = self.upload(self.make_zip("9.9.9", break_it=True))
        self.assertEqual(status, 200, data)
        st = self.wait_version(old, timeout=90)
        self.assertEqual(st["history"][0]["result"], "rolled back", st)
        self.assertIn("9.9.9", st["failed"])
        self.assertNotIn("broken release", open(os.path.join(self.root, "server.py")).read())
        self.assertFalse(os.path.exists(os.path.join(self.root, "NEW_FILE.md")))

    def test_not_a_zip_or_not_this_project_is_refused(self):
        self.start()
        self.assertEqual(self.upload(b"hello")[0], 400)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("other/readme.txt", "x")
        self.assertEqual(self.upload(buf.getvalue())[0], 200)  # accepted, then refused while checking
        end = time.time() + 20
        while time.time() < end:
            st = json.loads(self.req("GET", "/admin/server")[1])
            if st["error"]:
                break
            time.sleep(0.3)
        self.assertIn("does not contain LocalLLMServer", st["error"])
        self.assertEqual(self.info()["version"], st["version"])


class TestPerformanceModes(ProxyCase):
    def perf(self, body=None):
        if body is None:
            return json.loads(self.req("GET", "/admin/performance")[1])
        status, data = self.req("POST", "/admin/performance", body)
        self.assertEqual(status, 200, data)
        return json.loads(data)

    def test_modes_are_saved_and_shown_to_routers(self):
        self.start()
        self.assertEqual(self.perf()["mode"], "max")
        self.assertEqual(self.perf({"mode": "power_save"})["effective"], "power_save")
        self.assertEqual(json.loads(self.req("GET", "/admin/info")[1])["performance"], "power_save")
        self.assertEqual(self.req("POST", "/admin/performance", {"mode": "turbo"})[0], 400)
        with open(os.path.join(self.data_dir, "performance.json")) as f:
            self.assertEqual(json.load(f)["mode"], "power_save")

    def test_throttle_pauses_the_model_while_it_answers_then_ends(self):
        self.env["LLM_SERVER_THROTTLE_HOLD_SECONDS"] = "0"  # answer at once (slowly) instead of holding
        self.start()
        st = self.perf({"throttle_minutes": 1})
        self.assertEqual(st["effective"], "throttle")
        self.assertEqual(st["duty_pct"], 25)
        self.assertGreater(st["throttle_left_seconds"], 50)
        seen = []

        def watch():
            end = time.time() + 6
            while time.time() < end:
                out = subprocess.run(["ps", "-o", "stat=", "-p", str(self.pids()[-1])], capture_output=True, text=True).stdout
                seen.append(out.strip())
                time.sleep(0.05)
        t = threading.Thread(target=watch)
        t.start()
        status, data = self.chat("SLOW please")
        t.join()
        self.assertEqual(status, 200, data)
        self.assertTrue(any(s.startswith("T") for s in seen), seen[:20])  # it was paused (stopped) at times
        # the model can still be restarted while throttled (a paused process must not block that)
        self.assertEqual(self.req("POST", "/admin/restart", {})[0], 200)
        self.wait_for(lambda: self.status()["state"] == "ready", timeout=30, msg="ready after restart")
        st = self.perf({"throttle_minutes": 0})
        self.assertEqual(st["effective"], "max")
        self.assertEqual(self.chat("hello")[1]["choices"][0]["message"]["content"], "ok")

    def test_balanced_mode_spaces_requests_out(self):
        self.start()
        self.perf({"mode": "balanced"})
        t0 = time.time()
        self.chat("one")
        self.chat("two")
        self.assertGreaterEqual(time.time() - t0, 2.0)  # a 2 s gap between requests

    def test_throttle_holds_requests_and_never_refuses_them(self):
        self.env["LLM_SERVER_THROTTLE_HOLD_SECONDS"] = "2"
        self.env["LLM_SERVER_REJECT_WHEN_BUSY"] = "1"  # max mode would answer 429 when full
        self.env["LLM_SERVER_MAX_CONCURRENT"] = "1"
        self.start()
        self.perf({"throttle_minutes": 5})
        results = []

        def one(i):
            results.append(self.chat(f"request {i}"))
        t0 = time.time()
        threads = [threading.Thread(target=one, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual([r[0] for r in results], [200] * 4, results)  # all answered, none "busy"
        self.assertGreaterEqual(time.time() - t0, 2.0)  # held first
