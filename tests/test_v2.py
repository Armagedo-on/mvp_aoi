import unittest

from aoi import read
from engine import Engine, merge
from scripts.download_v2 import files
from scripts.evaluate import measure, overlap


class SecondStage(unittest.TestCase):
    def test_iou_boundaries(self):
        self.assertEqual(overlap([0, 0, 2, 2], [0, 0, 1, 2]), 0.5)
        gt = {"name": "x", "box": [0, 0, 1, 2]}
        data = {"one": {"gt": [gt], "pred": [gt | {"box": [0, 0, 2, 2], "score": 0.7}]}}
        result = measure(data, "x")
        self.assertEqual(result["tp"], 1)
        self.assertAlmostEqual(result["ap5095"], 0.1)

    def test_sources(self):
        a = {
            "name": "missing_component",
            "method": "A",
            "box": [0, 0, 10, 10],
            "status": "FAIL",
        }
        result = merge([a, a | {"method": "B"}, a | {"name": "burn"}], 0.5)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["also"][0]["method"], "B")

    def test_onnx(self):
        im = read("datasets/" + next(f for f in files if "/test/tombstone/" in f))
        engine = Engine()
        _, result = engine.inspect(im, model="Assembly", tomb=True)
        self.assertEqual(list(engine.models), ["Assembly"])
        hits = [b for b in result["boxes"] if b["name"] == "tombstone"]
        self.assertTrue(hits)
        self.assertTrue(all(b["status"] == "REVIEW REQUIRED" for b in hits))
        _, result = engine.inspect(im, model="Assembly", tomb=False)
        self.assertNotIn("tombstone", [b["name"] for b in result["boxes"]])

    def test_coordinates(self):
        from unittest.mock import Mock

        import numpy as np

        from aoi import tiled

        m = Mock()
        m.detect.side_effect = [
            ([], {"postprocess": 0}),
            (
                [{"name": "tombstone", "score": 0.7, "box": [2, 5, 8, 14]}],
                {"postprocess": 0},
            ),
        ]
        hits, _ = tiled(m, np.zeros((160, 200, 3), np.uint8), 160, 640, 0.25, 0.5)
        self.assertEqual(hits[0]["box"], [42, 5, 48, 14])
