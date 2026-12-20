"""Unit tests: the settings registry matches server.py, presets fill requests, settings are written safely."""
import json
import os
import re
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import presets  # noqa: E402
import settings_registry  # noqa: E402


def read(path):
    with open(path) as f:
        return f.read()


class TestRegistry(unittest.TestCase):
    def test_every_env_setting_is_documented_with_its_default(self):
        src = read(os.path.join(ROOT, "server.py"))
        calls = re.findall(r'_env\("([A-Z_]+)", ([^,)]+(?:\([^)]*\))?[^,)]*)', src)
        self.assertGreater(len(calls), 40)
        for name, default in calls:
            key = name.lower()
            self.assertIn(key, settings_registry.BY_KEY, f"{key} is read by server.py but not in settings_registry")
            documented = settings_registry.BY_KEY[key][1]
            default = default.strip()
            try:
                literal = json.loads(default.replace("'", '"'))
            except ValueError:
                continue  # computed default (hostname, binary path, ...): documented as None
            if isinstance(literal, (int, float)) and isinstance(documented, (int, float)):
                self.assertAlmostEqual(float(literal), float(documented), msg=key)
            elif documented is not None:
                self.assertEqual(literal, documented, key)

    def test_config_only_keys_are_documented(self):
        src = read(os.path.join(ROOT, "server.py"))
        for key in re.findall(r'_CONFIG\.get\("([a-z_]+)"', src):
            self.assertIn(key, settings_registry.BY_KEY, key)

    def test_groups_and_types_are_valid(self):
        groups = {g for g, _ in settings_registry.GROUPS}
        for key, _d, typ, group, level, doc in settings_registry.SETTINGS:
            self.assertIn(group, groups, key)
            self.assertIn(level, ("basic", "advanced"), key)
            self.assertTrue(typ in ("str", "int", "float", "bool", "json") or typ.startswith("choice:"), key)
            self.assertTrue(doc, key)

    def test_example_config_only_uses_known_keys(self):
        cfg = json.loads(read(os.path.join(ROOT, "config.example.json")))
        for key in cfg:
            if not key.startswith("_"):
                self.assertIn(key, settings_registry.BY_KEY, key)

    def test_coerce(self):
        c = settings_registry.coerce
        self.assertEqual(c("listen_port", "8081"), 8081)
        self.assertEqual(c("keep_awake", "off"), 0)
        self.assertEqual(c("keep_awake", True), 1)
        self.assertEqual(c("drafter_mode", "off"), "off")
        self.assertEqual(c("model_aliases", '{"a": "b/c"}'), {"a": "b/c"})
        self.assertIsNone(c("listen_port", ""))
        for bad in (("listen_port", "x"), ("drafter_mode", "maybe"), ("model_aliases", "[1"), ("nope", 1),
                    ("model_aliases", "3")):
            with self.assertRaises(ValueError, msg=bad):
                c(*bad)

    def test_write_config_merges_and_removes(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "config.json")
            with open(path, "w") as f:
                json.dump({"name": "a", "listen_port": 8080, "custom": 1}, f)
            cfg = settings_registry.write_config(path, {"listen_port": "9000", "name": None, "keep_awake": False})
            self.assertEqual(cfg, {"listen_port": 9000, "custom": 1, "keep_awake": 0})
            self.assertEqual(json.loads(read(path)), cfg)
            with self.assertRaises(ValueError):
                settings_registry.write_config(path, {"listen_port": "x"})
            self.assertEqual(json.loads(read(path)), cfg)  # unchanged after a bad value


class TestPresets(unittest.TestCase):
    P = presets.Presets({"Coder": {"model": "org/model", "temperature": 0.2, "max_tokens": 900, "thinking": False,
                                   "system_prompt": "Be terse.", "description": "code"},
                         "plain": {"top_p": 0.5}, "broken": "not a dict"})

    def test_lookup_is_case_insensitive_and_skips_invalid(self):
        self.assertIsNotNone(self.P.get("coder"))
        self.assertIsNotNone(self.P.get(" CODER "))
        self.assertIsNone(self.P.get("broken"))
        self.assertEqual([p["id"] for p in self.P.list()], ["Coder", "plain"])

    def test_fills_missing_values_only(self):
        body = {"model": "coder", "temperature": 0.9, "messages": [{"role": "user", "content": "hi"}]}
        model = presets.Presets.apply(self.P.get("coder"), body)
        self.assertEqual(model, "org/model")
        self.assertEqual(body["temperature"], 0.9)          # the request's own value wins
        self.assertEqual(body["max_tokens"], 900)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["messages"][0], {"role": "system", "content": "Be terse."})
        self.assertEqual(len(body["messages"]), 2)

    def test_system_prompt_is_prepended_once(self):
        body = {"messages": [{"role": "system", "content": "Existing."}, {"role": "user", "content": "x"}]}
        presets.Presets.apply(self.P.get("coder"), body)
        presets.Presets.apply(self.P.get("coder"), body)
        self.assertEqual(body["messages"][0]["content"], "Be terse.\n\nExisting.")

    def test_client_thinking_choice_wins(self):
        body = {"messages": [], "chat_template_kwargs": {"enable_thinking": True}}
        presets.Presets.apply(self.P.get("coder"), body)
        self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])

    def test_preset_without_model_means_default(self):
        body = {"messages": []}
        self.assertEqual(presets.Presets.apply(self.P.get("plain"), body), "")
        self.assertEqual(body["top_p"], 0.5)

    def test_max_completion_tokens_counts_as_given(self):
        body = {"messages": [], "max_completion_tokens": 50}
        presets.Presets.apply(self.P.get("coder"), body)
        self.assertNotIn("max_tokens", body)


if __name__ == "__main__":
    unittest.main()
