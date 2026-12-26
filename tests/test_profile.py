"""Unit tests for mlx_profile (memory budgeting + crash-adaptive state)."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mlx_profile as p  # noqa: E402

GiB = p.GiB
# Real config of mlx-community/Qwen3.8-27B-4bit (hybrid: 16 full-attention + 48 linear-attention layers)
QWEN_CFG = {"text_config": {"num_hidden_layers": 64, "num_attention_heads": 24, "num_key_value_heads": 4,
                            "head_dim": 256, "hidden_size": 5120, "max_position_embeddings": 262144,
                            "full_attention_interval": 4,
                            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 16}}
MODEL = {"weights_bytes": 15 * GiB, "kv_bytes_per_token": 65536, "max_context": 262144}
M1 = {"total_ram": 32 * GiB, "gpu_limit": 25 * GiB}
M5 = {"total_ram": 64 * GiB, "gpu_limit": 48 * GiB}


class TestBudget(unittest.TestCase):
    def test_kv_size_counts_only_full_attention_layers(self):
        self.assertEqual(p.kv_bytes_per_token(QWEN_CFG), 2 * 16 * 4 * 256 * 2)  # 64 KiB/token
        dense = {"num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "hidden_size": 4096}
        self.assertEqual(p.kv_bytes_per_token(dense), 2 * 32 * 8 * 128 * 2)

    def test_small_machine_gets_conservative_limits(self):
        pr = p.compute_profile(M1, MODEL)
        self.assertTrue(pr["fits"])
        self.assertLess(pr["max_context_tokens"], 70000)
        self.assertLess(pr["prompt_cache_bytes"], 3 * GiB)
        self.assertEqual(pr["prefill_step_size"], 512)
        # worst case (full context + full cache) must leave room inside the GPU limit
        worst = 15 * GiB + pr["max_context_tokens"] * 65536 + pr["prompt_cache_bytes"]
        self.assertLess(worst, 25 * GiB - 2 * GiB)

    def test_big_machine_scales_up_automatically(self):
        big, small = p.compute_profile(M5, MODEL), p.compute_profile(M1, MODEL)
        self.assertGreater(big["max_context_tokens"], 200000)
        self.assertGreater(big["prompt_cache_bytes"], 4 * small["prompt_cache_bytes"])
        self.assertEqual(big["prefill_step_size"], 512)  # ~256k context: small chunks (see PREFILL_TOKEN_PAIRS)
        self.assertEqual(p.compute_profile(M5, dict(MODEL, max_context=32768))["prefill_step_size"], 2048)

    def test_safety_factor_shrinks_limits(self):
        a, b = p.compute_profile(M1, MODEL, 1.0), p.compute_profile(M1, MODEL, 0.5)
        self.assertLess(b["max_context_tokens"], a["max_context_tokens"])
        self.assertLess(b["prompt_cache_bytes"], a["prompt_cache_bytes"])

    def test_model_that_barely_fits_is_flagged_but_still_gets_usable_minimums(self):
        pr = p.compute_profile({"total_ram": 16 * GiB, "gpu_limit": 10 * GiB}, MODEL)
        self.assertFalse(pr["fits"])
        self.assertGreaterEqual(pr["max_context_tokens"], 2048)

    def test_weights_guess_from_model_name(self):
        self.assertAlmostEqual(p._guess_weights_from_name("x/Foo-27B-4bit", 0) / GiB, 27e9 * 0.5 * 1.08 / GiB, places=1)


    def test_long_context_gets_smaller_prompt_chunks(self):
        hw = {"gpu_limit": int(55.7 * GiB)}
        # Qwen4-35B-A3B 6-bit (hybrid: 20 KB KV per token): ~210k context, so 512-token chunks (measured safe)
        qwen4 = {"weights_bytes": 46028786415, "kv_bytes_per_token": 20480, "max_context": 1048576}
        prof = p.compute_profile(hw, qwen4, apc=True)
        self.assertGreater(prof["max_context_tokens"], 200000)
        self.assertEqual(prof["prefill_step_size"], 512)
        short = dict(qwen4, max_context=32768)
        self.assertEqual(p.compute_profile(hw, short, apc=True)["prefill_step_size"], 1024)


class TestRequestClamp(unittest.TestCase):
    def setUp(self):
        self.pr = p.compute_profile(M1, MODEL)

    def test_small_request_untouched_but_capped_to_default(self):
        body = {"messages": [{"role": "user", "content": "hi"}]}
        ok, info = p.clamp_request(body, self.pr)
        self.assertTrue(ok)
        self.assertEqual(body["max_tokens"], self.pr["default_max_tokens"])

    def test_huge_max_tokens_is_clamped_to_remaining_room(self):
        body = {"messages": [{"role": "user", "content": "x" * 99000}], "max_tokens": 10 ** 7}
        ok, info = p.clamp_request(body, self.pr)
        self.assertTrue(ok)
        self.assertLessEqual(info["prompt_tokens_est"] + body["max_tokens"], self.pr["max_context_tokens"])

    def test_prompt_beyond_context_is_rejected_with_explanation(self):
        body = {"messages": [{"role": "user", "content": "x" * 400000}]}
        ok, msg = p.clamp_request(body, self.pr)
        self.assertFalse(ok)
        self.assertIn("tokens", msg)

    def test_client_smaller_max_tokens_is_respected(self):
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 50}
        p.clamp_request(body, self.pr)
        self.assertEqual(body["max_tokens"], 50)

    def test_max_completion_tokens_is_clamped_too(self):
        body = {"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 10 ** 7}
        p.clamp_request(body, self.pr)
        self.assertEqual(body["max_completion_tokens"], body["max_tokens"])
        self.assertLess(body["max_tokens"], 10 ** 6)


class TestAdaptiveState(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "adaptive.json")

    def test_oom_shrinks_and_persists_other_crashes_do_not(self):
        a = p.AdaptiveState(self.path)
        a.record_crash(False, "segfault")
        self.assertEqual(a.safety, 1.0)
        a.record_crash(True, "oom")
        self.assertEqual(a.safety, 0.8)
        self.assertEqual(p.AdaptiveState(self.path).safety, 0.8)  # survives restarts of the proxy

    def test_never_drops_below_floor(self):
        a = p.AdaptiveState(self.path)
        for _ in range(30):
            a.record_crash(True, "oom")
        self.assertEqual(a.safety, p.MIN_SAFETY)

    def test_recovers_slowly_after_a_quiet_day(self):
        a = p.AdaptiveState(self.path)
        a.record_crash(True, "oom", now=1000)
        self.assertFalse(a.maybe_recover(now=1000 + 3600))
        self.assertTrue(a.maybe_recover(now=1000 + 25 * 3600))
        self.assertEqual(a.safety, 0.85)
        self.assertFalse(a.maybe_recover(now=1000 + 26 * 3600))  # one notch per quiet day

    def test_corrupt_file_is_ignored(self):
        open(self.path, "w").write("{not json")
        self.assertEqual(p.AdaptiveState(self.path).safety, 1.0)


class TestLogSignatures(unittest.TestCase):
    def test_real_oom_traceback_lines_are_recognised(self):
        line = "RuntimeError: [METAL] Command buffer execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)."
        self.assertTrue(p.is_fatal_log_text(line))
        self.assertTrue(p.is_oom_log_text(line))
        self.assertTrue(p.is_fatal_log_text("Exception in thread Thread-1 (_generate):"))

    def test_normal_log_lines_are_not_fatal(self):
        for line in ("2026-09-30 23:11:45,208 - INFO - Prompt Cache: 6 sequences, 4.34 GB",
                     '127.0.0.1 - - [30/Sep/2026 23:11:45] "POST /v1/chat/completions HTTP/1.1" 200 -',
                     "UserWarning: mlx_lm.server is not recommended for production"):
            self.assertFalse(p.is_fatal_log_text(line), line)


def data_url(raw, mime="image/png"):
    import base64
    return f"data:{mime};base64," + base64.b64encode(raw).decode()


class TestImages(unittest.TestCase):
    PNG = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + (1920).to_bytes(4, "big") + (1080).to_bytes(4, "big") + b"\x08\x02\x00\x00\x00"
    # SOI, an APP0 segment, then SOF0 with height 600, width 800
    JPEG = (b"\xff\xd8" + b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
            + b"\xff\xc0\x00\x11\x08" + (600).to_bytes(2, "big") + (800).to_bytes(2, "big") + b"\x03" + b"\x00" * 9)
    GIF = b"GIF89a" + (320).to_bytes(2, "little") + (200).to_bytes(2, "little") + b"\x00" * 6
    WEBP = b"RIFF\x00\x00\x00\x00WEBPVP8X" + b"\x00" * 8 + (999).to_bytes(3, "little") + (499).to_bytes(3, "little")

    def test_sizes_are_read_from_the_header(self):
        self.assertEqual(p.image_size(data_url(self.PNG)), (1920, 1080))
        self.assertEqual(p.image_size(data_url(self.JPEG, "image/jpeg")), (800, 600))
        self.assertEqual(p.image_size(data_url(self.GIF, "image/gif")), (320, 200))
        self.assertEqual(p.image_size(data_url(self.WEBP, "image/webp")), (1000, 500))
        self.assertIsNone(p.image_size("https://example.com/cat.png"))
        self.assertIsNone(p.image_size("data:image/png;base64,!!!"))

    def test_estimate_counts_pixels_not_base64_text(self):
        url = data_url(self.PNG + os.urandom(3 * 1024 * 1024))  # 3 MB file, 1920x1080 pixels
        body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "describe"},
                                                          {"type": "image_url", "image_url": {"url": url}}]}]}
        est = p.estimate_prompt_tokens(body)
        self.assertEqual(p.count_images(body), 1)
        self.assertGreater(est, 1920 * 1080 // 1024)   # the image's tokens are counted...
        self.assertLess(est, 3000)                      # ...but not its 4 MB of base64
        self.assertEqual(body["messages"][0]["content"][1]["type"], "image_url")  # body not modified

    def test_unknown_or_huge_images_count_as_the_maximum(self):
        big = data_url(b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + (8000).to_bytes(4, "big") + (8000).to_bytes(4, "big"))
        cap = -(-p.VISION_MAX_PIXELS // p.PIXELS_PER_IMAGE_TOKEN) + p.IMAGE_TOKEN_OVERHEAD
        self.assertEqual(p.image_tokens({"type": "image_url", "image_url": {"url": big}}), cap)
        self.assertEqual(p.image_tokens({"type": "image_url", "image_url": {"url": "https://x/y.jpg"}}), cap)

    def test_text_only_bodies_are_estimated_as_before(self):
        body = {"messages": [{"role": "user", "content": "hello world"}]}
        self.assertEqual(p.count_images(body), 0)
        self.assertEqual(p.estimate_prompt_tokens(body), int(len(json.dumps(body["messages"])) / p.CHARS_PER_TOKEN) + 64)


class TestVisionModelDetection(unittest.TestCase):
    def test_vision_config_and_sampling_values(self):
        with tempfile.TemporaryDirectory() as d:
            json.dump({"vision_config": {"patch_size": 16}}, open(os.path.join(d, "config.json"), "w"))
            json.dump({"do_sample": True, "temperature": 1.0, "top_k": 20}, open(os.path.join(d, "generation_config.json"), "w"))
            self.assertTrue(p.is_vision_model(d))
            self.assertEqual(p.read_generation_values(d), {"temperature": 1.0, "top_k": 20})
            self.assertEqual(p.read_generation_defaults(d), {"--temp": "1.0", "--top-k": "20"})
            json.dump({"text_config": {}}, open(os.path.join(d, "config.json"), "w"))
            self.assertFalse(p.is_vision_model(d))
        self.assertFalse(p.is_vision_model("nobody/not-downloaded"))


if __name__ == "__main__":
    unittest.main()
