import json
import unittest
from pathlib import Path

from longscope.ranking import GRID, calibrate, decide, fuse, interval, tiou


class RankingTests(unittest.TestCase):
    def test_tail_windows(self):
        self.assertEqual(len(set(GRID)), 58)
        for width in (2, 4, 6, 8, 12, 16):
            self.assertIn((24 - width, 24), GRID)
        for j, (_, end) in enumerate(GRID):
            if end == 24:
                self.assertEqual(interval(j, 31.1)[1], 31.1)

    def test_temporal_overlap(self):
        self.assertEqual(tiou((0, 3), (1, 4)), 0.5)
        self.assertEqual(tiou((1, 2), (2, 3)), 0.0)
        with self.assertRaises(ValueError):
            tiou((1, 1), (0, 2))

    def test_lazy_bypass(self):
        outcome = decide(
            [1.0, 0.5, 0.4, 0.3, 0.2], self.fail, alpha=0.1, threshold=0.25
        )
        self.assertEqual((outcome["rank"], outcome["scored"]), (0, 0))

    def test_equality_routes_and_ties_keep_original_order(self):
        prior = [1.0, 0.5, 0.4, 0.3, 0.2]
        self.assertEqual(fuse(prior, [0.0, 1.0, 0.0, 0.0, 0.0], 0.5), 0)
        result = decide(
            prior, lambda: [0.0, 2.0, 0.0, 0.0, 0.0], alpha=0.5, threshold=0.5
        )
        self.assertEqual((result["rank"], result["scored"]), (1, 5))

    def test_invalid_scores(self):
        for delta in ([], [float("nan")] * 5):
            with self.assertRaises(ValueError):
                fuse([1] * 5, delta, 0.1)

    def test_calibration(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "development.json"
        rows = json.loads(path.read_bytes())
        result = calibrate(rows)
        self.assertEqual(len(result["out_of_fold"]["fold_policies"]), 5)
        self.assertEqual(result, calibrate(rows[::-1]))
        with self.assertRaises(ValueError):
            calibrate(rows[:4] * 2)
