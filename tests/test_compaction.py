"""Unit tests for compaction (shortening conversations that outgrow the context window)."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compaction as c  # noqa: E402
import mlx_profile as p  # noqa: E402

LIMIT = 20000


def agent_conversation(steps, result_chars=2000):
    """system + task + `steps` x (assistant tool call, tool result)."""
    msgs = [{"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Fix the failing tests in the repo."}]
    for i in range(steps):
        msgs.append({"role": "assistant", "content": f"Step {i}: looking at file_{i}.py",
                     "tool_calls": [{"id": f"c{i}", "type": "function",
                                     "function": {"name": "read_file", "arguments": json.dumps({"path": f"file_{i}.py"})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"contents of file {i} " + "x" * result_chars})
    return msgs


def tokens(msgs):
    return p.estimate_prompt_tokens({"messages": msgs})


class TestCompaction(unittest.TestCase):
    def setUp(self):
        self.comp = c.Compactor(trigger=0.85, target=0.55)

    def test_short_conversation_is_left_alone(self):
        body = {"messages": agent_conversation(3)}
        self.assertIsNone(self.comp.compact(body, LIMIT))

    def test_long_conversation_is_cut_to_target_keeping_task_and_recent_work(self):
        msgs = agent_conversation(60)
        self.assertGreater(tokens(msgs), LIMIT)
        r = self.comp.compact({"messages": msgs}, LIMIT)
        out = r["messages"]
        self.assertLessEqual(tokens(out), LIMIT * 0.55)
        self.assertEqual(out[0], msgs[0])                       # system prompt
        self.assertEqual(out[1], msgs[1])                       # the task
        self.assertTrue(out[2]["content"].startswith(c.NOTE_MARK))
        self.assertIn("read_file", out[2]["content"])           # outline of what was done
        self.assertEqual(out[-1], msgs[-1])                     # latest message unchanged
        self.assertNotEqual(out[3]["role"], "tool")             # never a result without its call
        self.assertEqual(out[3:], msgs[len(msgs) - len(out) + 3:])  # recent messages verbatim
        self.assertGreater(r["removed"], 0)

    def test_later_turns_reuse_the_same_cut_so_the_prefix_cache_still_matches(self):
        msgs = agent_conversation(60)
        first = self.comp.compact({"messages": msgs}, LIMIT)["messages"]
        msgs2 = msgs + agent_conversation(2)[2:]  # the next turn appends a little
        r2 = self.comp.compact({"messages": msgs2}, LIMIT)
        self.assertTrue(r2["reused"])
        self.assertEqual(r2["messages"][:len(first)], first)    # identical beginning

    def test_outgrowing_the_limit_again_makes_a_new_later_cut(self):
        msgs = agent_conversation(60)
        first = self.comp.compact({"messages": msgs}, LIMIT)
        grown = msgs + agent_conversation(40)[2:]
        r = self.comp.compact({"messages": grown}, LIMIT)
        self.assertFalse(r["reused"])
        self.assertGreater(r["removed"], first["removed"])
        self.assertLessEqual(tokens(r["messages"]), LIMIT * 0.55)

    def test_a_single_huge_message_is_shortened_in_the_middle(self):
        msgs = [{"role": "user", "content": "Summarize this log."},
                {"role": "assistant", "content": "ok", "tool_calls": [{"id": "a", "type": "function",
                                                                       "function": {"name": "cat", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "a", "content": "START " + "y" * 200000 + " END"}]
        r = self.comp.compact({"messages": msgs}, LIMIT)
        self.assertTrue(r["truncated"])
        last = r["messages"][-1]["content"]
        self.assertTrue(last.startswith("START") and last.endswith("END"))
        self.assertIn("characters removed by the server", last)
        self.assertLessEqual(tokens(r["messages"]), LIMIT * 0.6)

    def test_old_images_are_dropped_with_the_old_messages(self):
        msgs = agent_conversation(60)
        msgs[3] = dict(msgs[3], content=[{"type": "text", "text": "see"},
                                         {"type": "image_url", "image_url": {"url": "https://x/y.png"}}])
        out = self.comp.compact({"messages": msgs}, LIMIT)["messages"]
        self.assertEqual(p.count_images({"messages": out}), 0)

    def test_users_later_instructions_survive_in_the_outline(self):
        msgs = agent_conversation(60)
        msgs.insert(30, {"role": "user", "content": "Also: never touch the migrations folder."})
        out = self.comp.compact({"messages": msgs}, LIMIT)["messages"]
        self.assertIn("never touch the migrations folder", out[2]["content"])

    def test_learned_token_ratio_makes_compaction_start_earlier(self):
        msgs = agent_conversation(20)
        self.assertIsNone(self.comp.compact({"messages": msgs}, LIMIT))
        self.assertIsNotNone(self.comp.compact({"messages": msgs}, LIMIT, ratio=1.6))

    def test_forced_target_compacts_even_below_the_trigger(self):
        msgs = agent_conversation(14)
        r = self.comp.compact({"messages": msgs}, LIMIT, force_target=4000)
        self.assertLessEqual(tokens(r["messages"]), 4000)


class TestCacheFriendlyCompaction(unittest.TestCase):
    """soft_limit: compact early enough that the model server can reuse the conversation every turn."""
    def setUp(self):
        self.comp = c.Compactor(trigger=0.85, target=0.55)

    def test_soft_limit_compacts_well_before_the_context_limit(self):
        msgs = agent_conversation(20)  # ~14k tokens: far below 85% of 40k
        self.assertIsNone(self.comp.compact({"messages": msgs}, 40000))
        r = self.comp.compact({"messages": msgs}, 40000, soft_limit=10000)
        self.assertLessEqual(tokens(r["messages"]), 10000)
        self.assertFalse(r["truncated"])

    def test_big_recent_message_is_not_cut_to_the_soft_limit(self):
        msgs = agent_conversation(3) + [{"role": "user", "content": "Review this:\n" + "q" * 60000}]
        # ~20k tokens, the last message alone ~18k: over the soft limit, well within the real one
        self.assertIsNone(self.comp.compact({"messages": msgs}, 100000, soft_limit=10000))

    def test_soft_limit_never_shortens_messages_that_fit_the_real_limit(self):
        msgs = agent_conversation(20) + [{"role": "user", "content": "q" * 30000}]
        r = self.comp.compact({"messages": msgs}, 100000, soft_limit=12000)
        if r:
            self.assertFalse(r["truncated"])
            self.assertEqual(r["messages"][-1], msgs[-1])


class TestApcBudget(unittest.TestCase):
    # Measured on an M5 Pro 64 GB with Qwen3.8-27B 8-bit + its MTP drafter on mlx_vlm (APC default reserve):
    # 145,655 tokens were admitted, 154,995 refused.
    HW = {"total_ram": 64 * p.GiB, "gpu_limit": 55662788608}
    Q8 = {"weights_bytes": 29501218479, "kv_bytes_per_token": 65536, "max_context": 262144}
    Q4 = {"weights_bytes": 16054541349, "kv_bytes_per_token": 65536, "max_context": 262144}
    DRAFTER = 869 * 1024 * 1024

    def test_limit_stays_below_what_mlx_vlm_refused(self):
        pr = p.compute_profile(self.HW, self.Q8, apc=True, extra_bytes=self.DRAFTER, apc_reserve=5566278860)
        self.assertLess(pr["max_context_tokens"], 145655)
        self.assertGreater(pr["max_context_tokens"], 125000)

    def test_old_formula_overestimated_the_apc_limit(self):
        self.assertGreater(p.compute_profile(self.HW, self.Q8)["max_context_tokens"], 154995)

    def test_smaller_reserve_buys_context(self):
        a = p.compute_profile(self.HW, self.Q8, apc=True, extra_bytes=self.DRAFTER)
        self.assertGreater(a["max_context_tokens"], 150000)

    def test_256k_with_4bit_weights_or_8bit_kv_cache(self):
        q4 = p.compute_profile(self.HW, self.Q4, apc=True, extra_bytes=self.DRAFTER)
        q8kv8 = p.compute_profile(self.HW, self.Q8, apc=True, extra_bytes=self.DRAFTER, kv_bits=8)
        self.assertGreaterEqual(q4["max_context_tokens"], 250000)
        self.assertGreaterEqual(q8kv8["max_context_tokens"], 250000)

    def test_reuse_limit_matches_measurements(self):
        # Measured: every turn reused at 62k tokens; at 70k only the first follow-up; never at 95k.
        pr = p.compute_profile(self.HW, self.Q8, apc=True, extra_bytes=self.DRAFTER)
        self.assertGreaterEqual(pr["reuse_context_tokens"], 50000)
        self.assertLessEqual(pr["reuse_context_tokens"], 66000)

    def test_prefix_cache_can_hold_a_whole_long_conversation(self):
        pr = p.compute_profile(self.HW, self.Q8, apc=True, extra_bytes=self.DRAFTER)
        self.assertGreaterEqual(pr["prompt_cache_bytes"], pr["max_context_tokens"] * 65536)


class TestTokenCalibration(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.path = os.path.join(tempfile.mkdtemp(), "adaptive.json")

    def test_ratio_rises_at_once_falls_slowly_and_persists(self):
        a = p.AdaptiveState(self.path)
        self.assertEqual(a.token_ratio("m"), 1.0)
        a.observe_tokens("m", 132308, 154995)
        self.assertAlmostEqual(a.token_ratio("m"), 154995 / 132308 * p.TOKEN_RATIO_MARGIN, places=3)
        a.observe_tokens("m", 10000, 9000)
        self.assertGreater(a.token_ratio("m"), 1.1)
        self.assertGreater(p.AdaptiveState(self.path).token_ratio("m"), 1.1)

    def test_small_prompts_are_ignored(self):
        a = p.AdaptiveState(self.path)
        a.observe_tokens("m", 100, 400)
        self.assertEqual(a.token_ratio("m"), 1.0)

    def test_context_error_reads_like_openais(self):
        msg = p.context_exceeded_message(131072, 150000)
        self.assertIn("maximum context length is 131072 tokens", msg)


if __name__ == "__main__":
    unittest.main()
