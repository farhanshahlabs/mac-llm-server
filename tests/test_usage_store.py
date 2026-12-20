"""Unit tests for the usage statistics: the all-time range."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import usage_store  # noqa: E402

DAY = 86400


class TestAllTime(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = usage_store.UsageStore(os.path.join(self.tmp.name, "usage.db"))
        self.store.init()
        self.now = 1_800_000_000

    def tearDown(self):
        self.tmp.cleanup()

    def add(self, days_ago, tokens=10):
        self.store.log_request("m", tokens, tokens, 1000, ts=self.now - int(days_ago * DAY))

    def test_covers_every_request_with_growing_buckets(self):
        for d in (0, 1, 40, 100):
            self.add(d)
        st = self.store.stats("all", now=self.now)
        self.assertEqual(st["range"], "all")
        self.assertEqual(st["kpis"]["requests"], 4)
        self.assertEqual(st["prev"]["requests"], 0)
        self.assertEqual(st["bucket_seconds"], DAY)
        self.assertEqual(sum(st["series"]["ok"]), 4)
        self.assertEqual(st["all_time"]["since"], self.now - 100 * DAY)
        self.assertEqual(self.store.stats("30d", now=self.now)["kpis"]["requests"], 2)

        self.add(400)
        st = self.store.stats("all", now=self.now)
        self.assertEqual(st["bucket_seconds"], 7 * DAY)
        self.assertEqual(sum(st["series"]["ok"]), 5)
        self.add(1000)
        st = self.store.stats("all", now=self.now)
        self.assertEqual(st["bucket_seconds"], 30 * DAY)
        self.assertEqual(sum(st["series"]["ok"]), 6)

    def test_empty_database(self):
        st = self.store.stats("all", now=self.now)
        self.assertEqual(st["kpis"]["requests"], 0)
        self.assertGreaterEqual(len(st["series"]["t"]), 1)

    def test_last_hour(self):
        self.store.log_request("m", 5, 5, 100, ts=self.now - 600)
        self.store.log_request("m", 5, 5, 100, ts=self.now - 7200)  # an hour earlier: the comparison period
        st = self.store.stats("1h", now=self.now)
        self.assertEqual((st["range"], st["bucket_seconds"], len(st["series"]["t"])), ("1h", 120, 30))
        self.assertEqual(st["kpis"]["requests"], 1)
        self.assertEqual(sum(st["series"]["ok"]), 1)

    def test_unknown_range_falls_back_to_24h(self):
        self.assertEqual(self.store.stats("forever", now=self.now)["range"], "24h")


if __name__ == "__main__":
    unittest.main()
