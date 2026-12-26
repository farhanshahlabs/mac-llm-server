import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import reasoning  # noqa: E402

T = "{%- if reasoning_effort not in ('xhigh', 'medium', 'low') %}{{ raise_exception('x') }}{%- endif %}"


class TestReasoning(unittest.TestCase):
    def test_supported_levels_come_from_the_template_or_an_error_message(self):
        self.assertEqual(reasoning.supported_from_template(T), ["xhigh", "medium", "low"])
        self.assertIsNone(reasoning.supported_from_template("{{ messages }}"))
        self.assertEqual(reasoning.supported_from_message(
            "Unexpected reasoning effort high. Supported types are xhigh (default), medium, and low."),
            ["xhigh", "medium", "low"])

    def test_nearest_level_prefers_the_higher_on_a_tie(self):
        s = ["xhigh", "medium", "low"]
        self.assertEqual([reasoning.nearest(x, s) for x in ("high", "minimal", "max", "medium", "weird")],
                         ["xhigh", "low", "xhigh", "medium", "medium"])

    def test_normalize_rewrites_every_place_a_level_can_be(self):
        s = ["xhigh", "medium", "low"]
        b = {"reasoning": {"effort": "high"}}
        self.assertIn("high -> xhigh", reasoning.normalize(b, s))
        self.assertEqual(b["reasoning"]["effort"], "xhigh")
        b = {"reasoning_effort": "low"}
        self.assertIsNone(reasoning.normalize(b, s))
        b = {"reasoning_effort": "high"}
        self.assertIsNone(reasoning.normalize(b, None))  # the model doesn't restrict levels
        self.assertEqual(b["reasoning_effort"], "high")
        b = {"reasoning_effort": "none", "chat_template_kwargs": {"reasoning_effort": "none"}}
        reasoning.normalize(b, s)
        self.assertEqual(b, {"enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False}})


QWEN4 = ("{%- set enable_thinking = enable_thinking | default(none) -%}"
         "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}x{%- endif -%}"
         "{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}{{ tools }}")


class TestModelFields(unittest.TestCase):
    def test_levels_default_and_off_are_advertised(self):
        d = reasoning.describe(QWEN4)
        self.assertEqual((d["efforts"], d["default"], d["can_disable"]), (["xhigh", "high", "low", "off"], "high", True))
        f = reasoning.model_fields(d, vision=True)
        self.assertEqual(f["reasoning"]["supported_efforts"], ["xhigh", "high", "low", "none"])  # "off" -> "none"
        self.assertEqual(f["reasoning"]["default_effort"], "high")
        self.assertFalse(f["reasoning"]["mandatory"])
        self.assertEqual(f["capabilities"], ["completion", "vision", "thinking"])
        self.assertIn("tools", f["supported_parameters"])

    def test_on_off_only_and_no_thinking(self):
        f = reasoning.model_fields(reasoning.describe("{% if enable_thinking %}<think>{% endif %}"))
        self.assertEqual(f["reasoning"]["supported_efforts"], ["high", "none"])
        self.assertNotIn("reasoning_efforts", f)
        f = reasoning.model_fields(reasoning.describe("{{ messages }}"))
        self.assertEqual(f, {"capabilities": ["completion"]})
        self.assertEqual(reasoning.model_fields(reasoning.describe(None)), {"capabilities": ["completion"]})

    def test_a_level_overrides_enable_thinking_false(self):
        b = {"reasoning_effort": "low", "enable_thinking": False}
        reasoning.normalize(b, ["xhigh", "high", "low", "off"])
        self.assertIs(b["enable_thinking"], True)
        b = {"reasoning_effort": "off", "enable_thinking": True}
        reasoning.normalize(b, ["xhigh", "high", "low", "off"])
        self.assertIs(b["enable_thinking"], False)
        self.assertNotIn("reasoning_effort", b)


class TestOtherTemplates(unittest.TestCase):
    def test_open_levels_like_gpt_oss(self):
        t = ('{%- if not reasoning_effort is defined %}{%- set reasoning_effort = "medium" %}{%- endif %}'
             '{{- "Reasoning: " + reasoning_effort }}')
        d = reasoning.describe(t)
        self.assertIsNone(d["efforts"])  # no fixed list: requests are passed on unchanged
        f = reasoning.model_fields(d)
        self.assertEqual(f["reasoning"]["supported_efforts"], ["high", "medium", "low"])
        self.assertEqual(f["reasoning"]["default_effort"], "medium")
        self.assertNotIn("reasoning_efforts", f)
        self.assertEqual(reasoning.effective({}, d), "medium (default)")


class TestEffective(unittest.TestCase):
    def test_level_the_request_runs_with(self):
        q = reasoning.describe(QWEN4)
        self.assertEqual(reasoning.effective({"reasoning_effort": "LOW"}, q), "low")
        self.assertEqual(reasoning.effective({"reasoning": {"effort": "xhigh"}}, q), "xhigh")
        self.assertEqual(reasoning.effective({"enable_thinking": False}, q), "off")
        self.assertEqual(reasoning.effective({"chat_template_kwargs": {"enable_thinking": False}}, q), "off")
        self.assertEqual(reasoning.effective({"reasoning_effort": "none"}, q), "off")
        self.assertEqual(reasoning.effective({}, q), "high (default)")
        self.assertEqual(reasoning.effective({"enable_thinking": True}, q), "high")
        onoff = reasoning.describe("{% if enable_thinking %}<think>{% endif %}")
        self.assertEqual(reasoning.effective({}, onoff), "on (default)")
        self.assertIsNone(reasoning.effective({"reasoning_effort": "low"}, reasoning.describe("{{ messages }}")))


if __name__ == "__main__":
    unittest.main()
