"""Coordinates are continuous pixel edges in the stored image."""

import csv
import json
import xml.etree.ElementTree as ET

import numpy as np


def bounds(points):
    p = np.asarray(points, dtype=float)
    return [*p.min(axis=0).tolist(), *p.max(axis=0).tolist()]


def read_labels(path, kind, width, height, image_name=None):
    if kind == "yolo":
        result = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            cls, *coords = line.split()
            v = np.asarray(coords, dtype=float)
            if len(v) == 4:
                x, y, w, h = v * [width, height, width, height]
                result.append(
                    {
                        "original_class": cls,
                        "box": [x - w / 2, y - h / 2, x + w / 2, y + h / 2],
                    }
                )
            elif len(v) >= 6 and len(v) % 2 == 0:
                points = (v.reshape(-1, 2) * [width, height]).tolist()
                result.append(
                    {"original_class": cls, "polygon": points, "box": bounds(points)}
                )
            else:
                raise ValueError("Invalid YOLO row")
        return result
    if kind == "voc":
        root = ET.parse(path).getroot()
        for key, size in [("width", width), ("height", height)]:
            if (value := root.findtext("size/" + key)) is not None and int(
                value
            ) != size:
                raise ValueError("VOC image dimensions do not match")
        return [
            {
                "original_class": obj.findtext("name"),
                "box": [
                    float(obj.findtext("bndbox/" + k))
                    for k in ("xmin", "ymin", "xmax", "ymax")
                ],
                "rotated": obj.findtext("rotated") == "1",
            }
            for obj in root.findall("object")
        ]
    if kind == "csv":
        with path.open(newline="", encoding="utf-8-sig") as file:
            return [
                {
                    "original_class": row["class"],
                    "box": [float(row[k]) for k in ("xmin", "ymin", "xmax", "ymax")],
                }
                for row in csv.DictReader(file)
                if row["image"] == image_name
            ]
    if kind == "coco":
        data = json.loads(path.read_text(encoding="utf8"))
        frame = next((x for x in data["images"] if x["file_name"] == image_name), None)
        if frame is None or [frame["width"], frame["height"]] != [width, height]:
            raise ValueError("Missing or incompatible COCO image")
        labels = {c["id"]: c["name"] for c in data["categories"]}
        result = []
        for a in data["annotations"]:
            if a["image_id"] != frame["id"]:
                continue
            x, y, w, h = a["bbox"]
            row = {
                "original_class": labels[a["category_id"]],
                "box": [x, y, x + w, y + h],
            }
            if a.get("segmentation"):
                if not isinstance(a["segmentation"], list):
                    raise ValueError("Convert COCO RLE to a mask before import")
                row["polygons"] = [
                    np.asarray(p).reshape(-1, 2).tolist() for p in a["segmentation"]
                ]
            result.append(row)
        return result
    raise ValueError(f"Unknown format {kind}")


def validate_objects(objects, w, h):
    for obj in objects:
        x, y, u, v = obj["box"]
        eps = 1e-6
        if not (-eps <= x < u <= w + eps and -eps <= y < v <= h + eps):
            raise ValueError(f"Invalid box {obj['box']}")
        obj["box"] = [max(0, x), max(0, y), min(w, u), min(h, v)]
        for polygon in (
            [obj["polygon"]] if "polygon" in obj else obj.get("polygons", [])
        ):
            q = np.asarray(polygon)
            if q.shape[0] < 3 or not (
                np.isfinite(q).all()
                and (q >= -eps).all()
                and (q <= [w + eps, h + eps]).all()
            ):
                raise ValueError("Invalid polygon")
            if (
                abs(
                    np.dot(q[:, 0], np.roll(q[:, 1], 1))
                    - np.dot(q[:, 1], np.roll(q[:, 0], 1))
                )
                < 1e-6
            ):
                raise ValueError("Polygon has zero area")
