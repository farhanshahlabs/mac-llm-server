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


if __name__ == "__main__":
    unittest.main()
