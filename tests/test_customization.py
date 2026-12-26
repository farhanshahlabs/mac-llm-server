"""End-to-end tests for the customization features: API keys (+ per-key rate limits), presets, the settings
endpoint and log rotation while running. Same fake model server as test_server.py."""
import http.client
import json
import os
import socket
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_server import ProxyCase, free_port  # noqa: E402


class ConfigCase(ProxyCase):
    config = {}

    def setUp(self):
        super().setUp()
        self.config_path = os.path.join(self.tmp.name, "config.json")
        with open(self.config_path, "w") as f:
            json.dump(self.config, f)
        self.env["LLM_SERVER_CONFIG"] = self.config_path

    def call(self, method, path, body=None, key=None, timeout=30):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
        r = conn.getresponse()
        data = r.read()
        hdrs = dict(r.getheaders())
        conn.close()
        try:
            data = json.loads(data)
        except ValueError:
            pass
        return r.status, data, hdrs


class TestApiKeys(ConfigCase):
    config = {"api_keys": {"sk-team": "team", "sk-bot": {"label": "ci-bot", "rpm": 2}}}
    msg = {"messages": [{"role": "user", "content": "hi"}]}

    def test_keys_guard_the_api_and_admin_changes_but_not_the_pages(self):
        self.start()
        status, data, hdrs = self.call("POST", "/v1/chat/completions", self.msg)
        self.assertEqual(status, 401)
        self.assertEqual(data["error"]["code"], "invalid_api_key")
        self.assertEqual(self.call("POST", "/v1/chat/completions", self.msg, key="wrong")[0], 401)
        self.assertEqual(self.call("GET", "/v1/models")[0], 401)
        self.assertEqual(self.call("POST", "/admin/stop")[0], 401)
        self.assertEqual(self.call("POST", "/v1/chat/completions", self.msg, key="sk-team")[0], 200)
        # the dashboard and chat pages and their read-only data stay open
        for path in ("/dashboard", "/chat", "/admin/status", "/admin/health", "/api/stats"):
            self.assertEqual(self.call("GET", path)[0], 200, path)
        # usage is recorded per key label, not per IP
        stats = self.call("GET", "/api/stats?range=24h")[1]
        self.assertIn("team", [r["client"] for r in stats["recent"]])

    def test_rate_limit_per_key(self):
        self.start()
        self.assertEqual(self.call("POST", "/v1/chat/completions", self.msg, key="sk-bot")[0], 200)
        self.assertEqual(self.call("POST", "/v1/chat/completions", self.msg, key="sk-bot")[0], 200)
        status, data, hdrs = self.call("POST", "/v1/chat/completions", self.msg, key="sk-bot")
        self.assertEqual(status, 429)
        self.assertEqual(data["error"]["code"], "rate_limited")
        self.assertIn("Retry-After", hdrs)
        self.assertEqual(self.call("POST", "/v1/chat/completions", self.msg, key="sk-team")[0], 200)  # others unaffected

    def test_big_rejected_request_still_gets_a_clean_answer(self):
        self.start()
        big = {"messages": [{"role": "user", "content": "x" * 3_000_000}]}  # a long agent prompt, no key
        status, data, _ = self.call("POST", "/v1/chat/completions", big)
        self.assertEqual(status, 401)
        self.assertEqual(data["error"]["code"], "invalid_api_key")

    def test_settings_never_show_keys(self):
        self.start()
        view = self.call("GET", "/admin/settings")[1]
        text = json.dumps(view)
        self.assertNotIn("sk-team", text)
        self.assertNotIn("sk-bot", text)
        keys = next(s for s in view["settings"] if s["key"] == "api_keys")
        self.assertEqual(keys["value"], {"keys": 2, "labels": ["ci-bot", "team"]})
        self.assertTrue(keys["readonly"])
        status, data, _ = self.call("POST", "/admin/settings", {"changes": {"api_keys": {}}}, key="sk-team")
        self.assertEqual(status, 400)


class TestClientTags(ProxyCase):
    def test_a_routers_client_tag_is_shown_with_where_it_came_from(self):
        self.start()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]})
        for tag in ("jira-bot", "bad tag!<script>", ""):
            conn.request("POST", "/v1/chat/completions", body=body,
                         headers={"Content-Type": "application/json", "X-Client": tag})
            self.assertEqual(conn.getresponse().read() and 200, 200)
        conn.close()
        stats = json.loads(self.req("GET", "/api/stats?range=24h")[1])
        clients = sorted(r["client"] for r in stats["recent"])
        self.assertEqual(clients, ["127.0.0.1", "bad-tag-script via 127.0.0.1", "jira-bot via 127.0.0.1"])


class TestPresetsEndToEnd(ConfigCase):
    config = {"presets": {"terse": {"system_prompt": "Be terse.", "temperature": 0.1, "max_tokens": 77,
                                    "description": "short answers"}}}

    def test_preset_is_a_model_and_fills_the_request(self):
        self.start()
        models = self.call("GET", "/v1/models")[1]["data"]
        preset = next(m for m in models if m["id"] == "terse")
        self.assertEqual(preset["owned_by"], "preset")
        self.assertEqual(preset["preset_of"], "fake/model")
        self.assertEqual(preset["description"], "short answers")

        status, data, hdrs = self.call("POST", "/v1/chat/completions",
                                       {"model": "terse", "messages": [{"role": "user", "content": "ECHO_TOKENS"}]})
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("X-LocalLLM-Preset"), "terse")
        self.assertEqual(data["choices"][0]["message"]["content"].strip(), "max_tokens=77")  # the preset's max_tokens reached the model

        status, data, _ = self.call("POST", "/v1/chat/completions",
                                    {"model": "terse", "messages": [{"role": "user", "content": "ECHO_PROMPT x"}]})
        self.assertTrue(data["choices"][0]["message"]["content"].startswith("Be terse."))


class TestSettingsEndpoint(ConfigCase):
    config = {"name": "box"}

    def test_view_and_write(self):
        self.start()
        view = self.call("GET", "/admin/settings")[1]
        self.assertTrue(view["editable"])  # the test client is on this machine
        name = next(s for s in view["settings"] if s["key"] == "name")
        self.assertEqual((name["value"], name["source"]), ("box", "config"))
        port = next(s for s in view["settings"] if s["key"] == "listen_port")
        self.assertEqual(port["source"], "env")
        self.assertTrue(port["readonly"])
        self.assertFalse(view["restart_needed"])

        status, data, _ = self.call("POST", "/admin/settings", {"changes": {"idle_switch_seconds": "120", "name": None}})
        self.assertEqual(status, 200, data)
        self.assertTrue(data["restart_needed"])
        with open(self.config_path) as f:
            self.assertEqual(json.load(f), {"idle_switch_seconds": 120})
        status, data, _ = self.call("POST", "/admin/settings", {"changes": {"idle_switch_seconds": "soon"}})
        self.assertEqual(status, 400)
        self.assertIn("idle_switch_seconds", data["error"])

    def test_connect_info(self):
        self.start()
        info = self.call("GET", "/admin/connect")[1]
        self.assertEqual(info["base_urls"][0], f"http://localhost:{self.port}/v1")
        self.assertFalse(info["lan"])
        self.assertFalse(info["key_required"])
        self.assertIn("fake/model", info["models"])


class TestPortSettings(ConfigCase):
    """Ports set in config.json (not the environment), so the Settings card may change them."""

    def setUp(self):
        super().setUp()
        self.env.pop("LLM_SERVER_LISTEN_PORT")
        self.env.pop("LLM_SERVER_UPSTREAM_PORT")
        with open(self.config_path, "w") as f:
            json.dump({"listen_port": self.port, "upstream_port": self.up_port}, f)

    def test_bad_ports_are_refused_before_saving(self):
        self.start()
        taken = socket.socket()
        taken.bind(("127.0.0.1", 0))
        taken.listen(1)
        try:
            for changes, word in (({"listen_port": 80}, "between"), ({"listen_port": 70000}, "between"),
                                  ({"listen_port": self.up_port}, "different"),
                                  ({"upstream_port": taken.getsockname()[1]}, "in use"),
                                  ({"listen_port": taken.getsockname()[1]}, "in use")):
                status, data, _ = self.call("POST", "/admin/settings", {"changes": changes})
                self.assertEqual(status, 400, changes)
                self.assertIn(word, data["error"], changes)
        finally:
            taken.close()
        with open(self.config_path) as f:
            self.assertEqual(json.load(f), {"listen_port": self.port, "upstream_port": self.up_port})

    def test_new_listen_port_applies_after_restart(self):
        self.start()
        new_port = free_port()
        status, data, _ = self.call("POST", "/admin/settings", {"changes": {"listen_port": new_port}})
        self.assertEqual(status, 200, data)
        status, data, _ = self.call("POST", "/admin/restart_server")
        self.assertEqual((status, data["port"]), (200, new_port))
        old_port, self.port = self.port, new_port
        self.wait_for(lambda: self._healthy(), timeout=40, msg="the server on its new port")
        self.assertEqual(self.chat("hi")[0], 200)
        with self.assertRaises(OSError):
            http.client.HTTPConnection("127.0.0.1", old_port, timeout=2).request("GET", "/admin/health")

    def _healthy(self):
        try:
            return self.call("GET", "/admin/health", timeout=2)[0] == 200
        except OSError:
            return False


class TestLogRotation(ProxyCase):
    extra_env = {"LLM_SERVER_LOG_MAX_MB": "1", "LLM_SERVER_LOG_KEEP": "2"}

    def test_child_log_is_rotated_while_running(self):
        log = os.path.join(self.tmp.name, "logs", "mlxserver-child.log")
        with open(log, "w") as f:
            f.write("old\n" * 400_000)  # ~1.6 MB before start: rotated at startup
        self.start()
        self.assertTrue(os.path.exists(log + ".1"))
        self.assertLess(os.path.getsize(log), 1024 * 1024)
        with open(log, "a") as f:
            f.write("new\n" * 400_000)  # grows past the limit while running
        self.wait_for(lambda: os.path.exists(log + ".2"), timeout=20, msg="rotation while running")
        self.assertLess(os.path.getsize(log), 1024 * 1024)
        self.assertEqual(self.chat("hi")[0], 200)  # the model still answers and logs after the rotation


if __name__ == "__main__":
    unittest.main()
