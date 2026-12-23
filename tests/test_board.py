import unittest

import numpy as np

from board import crop, inspect_reference
from scripts.evaluate import match
from scripts.threshold_v3 import metrics


class TestBoard(unittest.TestCase):
    def test_crop_edges(self):
        im = np.zeros((20, 30, 3), np.uint8)
        self.assertEqual(crop(im, {"box": [0, 0, 20, 20]}, 0.5).shape, (20, 30, 3))

    def test_no_registration(self):
        im = np.zeros((100, 100, 3), np.uint8)
        aligned, diff, result = inspect_reference(im, im)
        self.assertIsNone(aligned)
        self.assertIsNone(diff)
        self.assertEqual(result["status"], "NOT INSPECTED")

    def test_duplicate(self):
        b = {"name": "component", "box": [0, 0, 3, 3], "score": 0.9}
        _, _, hits = match({"image": {"gt": [b], "pred": [b, b]}}, "component")
        self.assertEqual(hits.tolist(), [True, False])

    def test_split_false_alarms(self):
        rows = [
            {"score": s, "label": l}
            for s, l in [(0.46, "tombstone"), (0.4, "ok"), (0.7, "ok"), (0.8, "shift")]
        ]
        m = metrics(rows, 0.46)
        self.assertEqual(
            [m[k] for k in ["tp", "fp", "fn", "tn", "healthy", "other"]],
            [1, 2, 0, 1, 1, 1],
        )
