"""Capture aggregation tests. Run with python -m unittest discover -s scripts/audition."""

import unittest

from run_mlx_captures import merge_tracks


class MergeTracksTest(unittest.TestCase):
    def test_independent_clocks_and_weighted_stats(self):
        en = {
            "model_id": "dual",
            "duration_ms": 1000,
            "hardware": "Mac",
            "events": [{"t_ms": 80}],
            "wall_ms": 1000,
            "cpu_percent_core": 30,
            "pass_count": 2,
            "avg_pass_ms": 20,
            "max_pass_ms": 30,
            "final_en_transcript": ["hello"],
        }
        ko = dict(
            en,
            events=[{"t_ms": 70}],
            wall_ms=2000,
            cpu_percent_core=60,
            pass_count=1,
            avg_pass_ms=50,
            max_pass_ms=50,
            final_ko_transcript=["안녕"],
        )
        trace = merge_tracks(en, ko)
        self.assertEqual(trace["events"], [{"t_ms": 70}, {"t_ms": 80}])
        self.assertEqual(trace["final_en_transcript"], ["hello"])
        self.assertEqual(trace["final_ko_transcript"], ["안녕"])
        self.assertEqual(trace["duration_ms"], 1000)
        self.assertEqual(trace["wall_ms"], 3000)
        self.assertEqual(trace["cpu_percent_core"], 50)
        self.assertEqual(trace["pass_count"], 3)
        self.assertEqual(trace["avg_pass_ms"], 30)
        self.assertEqual(trace["max_pass_ms"], 50)

    def test_swift_omits_optional_metrics_without_passes(self):
        empty = {
            "model_id": "dual",
            "duration_ms": 1000,
            "hardware": "Mac",
            "events": [],
            "wall_ms": 1000,
            "cpu_percent_core": 1,
            "pass_count": 0,
            "final_ko_transcript": [],
        }
        self.assertIsNone(merge_tracks(empty, empty)["avg_pass_ms"])
        with self.assertRaises(ValueError):
            merge_tracks(empty, dict(empty, duration_ms=2000))
