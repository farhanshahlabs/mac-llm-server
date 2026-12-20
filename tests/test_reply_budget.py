"""Unit tests for reply_budget (keeping replies inside max_tokens)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import reply_budget as rb  # noqa: E402


class TestThinkingBudget(unittest.TestCase):
    def test_leaves_a_share_of_the_reply_for_the_answer(self):
        self.assertEqual(rb.thinking_budget(8192, 75, 1024), 6144)
        self.assertEqual(rb.thinking_budget(32768, 75, 1024), 24576)

    def test_always_leaves_the_minimum_answer_room(self):
        self.assertEqual(rb.thinking_budget(2048, 75, 1024), 1024)
        self.assertEqual(rb.thinking_budget(8192, 100, 1024), 7168)

    def test_no_budget_for_tiny_replies_bad_values_or_when_off(self):
        for args in [(1, 75, 1024), (1200, 75, 1024), (None, 75, 1024), ("x", 75, 1024), (8192, 0, 1024)]:
            self.assertIsNone(rb.thinking_budget(*args), args)


class TestHint(unittest.TestCase):
    def test_appended_to_the_system_message_with_a_rounded_number(self):
        body = {"messages": [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "hi"}]}
        self.assertTrue(rb.add_hint(body, 8500))
        sys_msg = body["messages"][0]["content"]
        self.assertTrue(sys_msg.startswith("You are an agent.\n\n" + rb.HINT_MARK))
        self.assertIn("about 8192 tokens", sys_msg)
        self.assertEqual(len(body["messages"]), 2)

    def test_same_note_every_turn_and_never_twice(self):
        a = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "1"}]}
        b = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "2"}]}
        rb.add_hint(a, 8192)
        rb.add_hint(b, 8300)  # client recomputed max_tokens slightly: system message (prefix cache) unchanged
        self.assertEqual(a["messages"][0], b["messages"][0])
        self.assertFalse(rb.add_hint(a, 8192))
        self.assertEqual(a["messages"][0]["content"].count(rb.HINT_MARK), 1)

    def test_content_parts_and_developer_role(self):
        body = {"messages": [{"role": "developer", "content": [{"type": "text", "text": "S"}]}]}
        rb.add_hint(body, 4096)
        parts = body["messages"][0]["content"]
        self.assertEqual(parts[0], {"type": "text", "text": "S"})
        self.assertIn(rb.HINT_MARK, parts[1]["text"])
        self.assertFalse(rb.add_hint(body, 4096))

    def test_system_message_is_added_when_there_is_none(self):
        body = {"messages": [{"role": "user", "content": "hi"}]}
        self.assertTrue(rb.add_hint(body, 4096))
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertEqual(body["messages"][1], {"role": "user", "content": "hi"})

    def test_tiny_requests_and_non_chat_bodies_are_left_alone(self):
        body = {"messages": [{"role": "user", "content": "title?"}]}
        self.assertFalse(rb.add_hint(body, 50))
        self.assertEqual(len(body["messages"]), 1)
        self.assertFalse(rb.add_hint({"prompt": "x"}, 4096))


if __name__ == "__main__":
    unittest.main()
