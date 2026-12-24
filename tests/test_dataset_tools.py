import tempfile
import unittest
from pathlib import Path

import numpy as np

from dataset_tools.augmentation import warp
from dataset_tools.converters import read_labels, validate_objects
from dataset_tools.inventory import audit


class DatasetToolsTest(unittest.TestCase):
    def test_yolo_polygon_and_invalid_bbox(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.txt"
            path.write_text("0 .1 .1 .2 .1 .2 .2\n0 .98 .5 .5 .2")
            good, bad = read_labels(path, "yolo", 100, 80)
            self.assertEqual(good["box"], [10, 8, 20, 16])
            with self.assertRaises(ValueError):
                validate_objects([bad], 100, 80)

    def test_warp_box_and_mask(self):
        im = np.zeros((80, 100, 3), np.uint8)
        mask = np.zeros(im.shape[:2], np.uint8)
        mask[10:30, 10:30] = 255
        matrix = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 7.0]])
        _, objects, transformed = warp(
            im, [{"box": [10, 10, 30, 30]}], matrix, mask=mask
        )
        self.assertEqual(objects[0]["box"], [15, 17, 35, 37])
        self.assertEqual(transformed[17:37, 15:35].sum(), mask.sum())
        with self.assertRaisesRegex(ValueError, "crosses"):
            warp(im, [{"box": [80, 10, 100, 30]}], matrix)

    def test_exact_duplicate_prefers_holdout(self):
        common = {
            "domain": "component_roi",
            "board_id": None,
            "pixel_checksum": "same",
            "checksum": "same",
            "dhash": "0",
        }
        train = common | {"split": "train", "image_id": "a"}
        test = common | {"split": "test", "image_id": "b"}
        self.assertTrue(audit([train, test])[0]["cross_split"])
        self.assertEqual(train["excluded_reason"], "exact_duplicate")
        self.assertNotIn("excluded_reason", test)
