"""translation.py: plain chat requests -> TranslateGemma's own prompt.  Run: /usr/bin/python3 -m unittest tests.test_translation"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import translation as t  # noqa: E402


def ask(text, **extra):
    body = dict({"model": "x", "messages": [{"role": "user", "content": text}]}, **extra)
    new, info = t.prepare(body)
    return new, info


class TestDetect(unittest.TestCase):
    def test_languages(self):
        self.assertEqual(t.detect("Hyvää huomenta! Miten voit tänään?"), "fi")
        self.assertEqual(t.detect("Kiitos paljon avusta"), "fi")
        self.assertEqual(t.detect("The meeting is moved to Thursday afternoon."), "en")
        self.assertEqual(t.detect("مرحبا، كيف حالك اليوم؟"), "ar")
        self.assertEqual(t.detect("آپ کیسے ہیں؟ میں ٹھیک ہوں۔"), "ur")
        self.assertEqual(t.detect("Привет, как дела?"), "ru")
        self.assertEqual(t.detect("Jag är på väg till Åbo."), "sv")
        self.assertEqual(t.detect("Good night"), "en")
        self.assertEqual(t.detect("Tervetuloa Helsinkiin"), "fi")


class TestPrepare(unittest.TestCase):
    def test_default_pair_finnish_english_both_ways(self):
        new, info = ask("Hyvää huomenta, tervetuloa kokoukseen.")
        self.assertEqual((info["source"], info["target"]), ("fi", "en"))
        prompt = new["messages"][0]["content"]
        self.assertTrue(prompt.startswith("You are a professional Finnish (fi) to English (en) translator."))
        self.assertTrue(prompt.endswith("into English:\n\n\nHyvää huomenta, tervetuloa kokoukseen."))
        self.assertEqual(ask("Good morning, welcome to the meeting.")[1]["target"], "fi")
        self.assertEqual(ask("مرحبا، كيف حالك؟")[1]["target"], "en")

    def test_instructions_in_the_message(self):
        new, info = ask("Translate to Urdu: The train leaves at nine.")
        self.assertEqual((info["source"], info["target"]), ("en", "ur"))
        self.assertTrue(new["messages"][0]["content"].endswith("\n\n\nThe train leaves at nine."))
        self.assertEqual(ask("Please translate the following text from English into Arabic:\nHello")[1]["target"], "ar")
        info = ask("Käännä englanniksi: Hyvää yötä")[1]
        self.assertEqual((info["source"], info["target"]), ("fi", "en"))
        self.assertEqual(ask("translate into finnish - see you tomorrow")[1]["target"], "fi")

    def test_fields_system_prompt_and_structured_content(self):
        self.assertEqual(ask("Hello", source_lang="English", target_lang="ar")[1]["target"], "ar")
        body = {"messages": [{"role": "system", "content": "You translate everything into Urdu."},
                             {"role": "user", "content": "Good night"}]}
        self.assertEqual(t.prepare(body)[1]["target"], "ur")
        body = {"messages": [{"role": "user", "content": [{"type": "text", "source_lang_code": "fi",
                                                           "target_lang_code": "ar", "text": "Kiitos"}]}]}
        new, info = t.prepare(body)
        self.assertEqual((info["source"], info["target"]), ("fi", "ar"))
        self.assertTrue(new["messages"][0]["content"].endswith("Kiitos"))

    def test_only_last_user_message_and_sensible_max_tokens(self):
        body = {"messages": [{"role": "user", "content": "Hei"}, {"role": "assistant", "content": "Hi"},
                             {"role": "user", "content": "Nähdään huomenna"}], "target_lang": "en"}
        new, _ = t.prepare(body)
        self.assertEqual(len(new["messages"]), 1)
        self.assertIn("Nähdään huomenna", new["messages"][0]["content"])
        self.assertNotIn("target_lang", new)
        self.assertEqual(new["max_tokens"], 256)
        self.assertIn("<end_of_turn>", new["stop"])
        self.assertEqual(t.prepare(dict(body, max_tokens=50))[0]["max_tokens"], 50)

    def test_nothing_to_translate(self):
        self.assertIsNone(t.prepare({"messages": []})[0])
        self.assertIsNone(ask("Translate to Finnish:")[0])

    def test_template_renders_like_the_original(self):
        try:
            import jinja2
        except ImportError:
            self.skipTest("jinja2 not installed")
        out = jinja2.Template(t.PLAIN_GEMMA_TEMPLATE).render(
            bos_token="<bos>", add_generation_prompt=True, messages=[{"role": "user", "content": "PROMPT "}])
        self.assertEqual(out, "<bos><start_of_turn>user\nPROMPT<end_of_turn>\n<start_of_turn>model\n")


if __name__ == "__main__":
    unittest.main()
