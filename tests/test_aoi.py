import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from aoi import CLASSES, CONFIG, Detector, read, save, verdict
from scripts.evaluate import MAP, measure


class Checks(unittest.TestCase):
    def test_files(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "плата.png"
            with self.assertRaises(FileNotFoundError):
                read(p)
            p.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                read(p)
            im = np.zeros((80, 80, 3), np.uint8)
            save(p, im, {"boxes": [], "status": verdict([], 0.25)})
            np.testing.assert_array_equal(read(p), im)
            self.assertEqual(
                json.loads(p.with_suffix(".json").read_text())["status"],
                "NO DEFECTS DETECTED",
            )
            self.assertTrue(p.with_suffix(".csv").exists())

    def test_settings(self):
        self.assertEqual(CONFIG["size"], 640)
        self.assertEqual(MAP[4], CLASSES[0])
        self.assertEqual(CLASSES[4], "missing_component")
        self.assertEqual(verdict([{"score": 0.15}], 0.25), "REVIEW REQUIRED")

    def test_metrics(self):
        g = {"name": "a", "box": [0, 0, 10, 10]}
        data = {
            "one": {"gt": [g], "pred": [g | {"score": 0.9}, g | {"score": 0.8}]},
            "two": {"gt": [g], "pred": [g | {"name": "b", "score": 0.7}]},
        }
        r = measure(data, "a")
        self.assertEqual((r["tp"], r["fp"], r["fn"], r["f1"]), (1, 1, 1, 0.5))
        self.assertAlmostEqual(r["ap50"], 51 / 101)

    def test_real(self):
        im = read("datasets/mostly-ok.png")
        out, r = Detector().inspect(im)
        self.assertEqual(out.shape, im.shape)
        self.assertEqual(r["status"], "FAIL")
        self.assertIn("burn", [b["name"] for b in r["boxes"]])
        for b in r["boxes"]:
            self.assertEqual(len(b["box"]), 4)
            self.assertTrue(0 < b["score"] <= 1)

    def test_tiles(self):
        from unittest.mock import Mock

        from aoi import tiled, tiles

        im = np.zeros((200, 300, 3), np.uint8)
        for _, _, patch in tiles(im, 160):
            patch[:] = 1
        self.assertTrue(im.all())
        model = Mock()
        model.detect.side_effect = [
            (
                [{"name": "burn", "box": [x, 10, x + 20, 50], "score": 0.8}],
                {"postprocess": 0},
            )
            for x in [110, 70]
        ]
        boxes, _ = tiled(model, im[:160, :200], 160, 640, 0.25, 0.5)
        self.assertEqual(len(boxes), 1)

    def test_alignment(self):
        from scripts.reference import compare

        im = np.zeros((100, 100, 3), np.uint8)
        self.assertEqual(compare(im, im)[1]["status"], "REVIEW REQUIRED")
        board = read("datasets/mostly-ok.png")
        self.assertEqual(compare(board, board)[1]["boxes"], [])
