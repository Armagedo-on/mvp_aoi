import csv
import json
import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from scripts.download_assets import MODEL_HASH

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ["YOLO_AUTOINSTALL"] = "false"
CLASSES = [
    "insufficient_solder",
    "excess_solder",
    "solder_bridge",
    "solder_void",
    "missing_component",
    "shifted_component",
    "burn",
    "physical_damage",
    "oxidation",
]
TARGETS = [
    "missing_component",
    "tombstone",
    "skewed_component",
    "shifted_component",
    "flipped_component",
    "solder_bridge",
]
CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
OUT = Path("outputs")


def read(path):
    im = (
        cv.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv.IMREAD_COLOR)
        if Path(path).stat().st_size
        else None
    )
    if im is None:
        raise ValueError(f"Некорректное изображение {path}")
    return im


def png(path, im):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(cv.imencode(".png", im)[1].tobytes())


def draw(im, boxes, color=(40, 100, 255)):
    out = im.copy()
    for b in boxes:
        x, y, u, v = map(round, b["box"])
        label = b["name"] + (f" {b['score']:.2f}" if "score" in b else "")
        cv.rectangle(out, (x, y), (u, v), color, 3)
        w = cv.getTextSize(label, 0, 0.62, 2)[0][0] + 10
        x = max(0, min(x, im.shape[1] - w))
        y = max(24, y)
        cv.rectangle(out, (x, y - 24), (x + w, y), (30, 28, 21), -1)
        cv.putText(out, label, (x + 4, y - 6), 0, 0.62, color, 2, cv.LINE_AA)
    return out


def table(path, rows, keys=None):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=keys or rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save(path, im, result):
    path = Path(path)
    png(path, im)
    path.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf8")
    table(
        path.with_suffix(".csv"),
        result["boxes"],
        list(
            dict.fromkeys(
                ["name", "score", "box"] + [k for b in result["boxes"] for k in b]
            )
        ),
    )


def verdict(boxes, conf):
    if any(b["score"] >= conf for b in boxes):
        return "FAIL"
    return "REVIEW REQUIRED" if boxes else "NO DEFECTS DETECTED"


class Detector:
    def __init__(self):
        import torch
        from ultralytics import YOLO

        if CONFIG["low_memory"]:
            torch.set_num_threads(CONFIG["threads"])
            cv.setNumThreads(CONFIG["threads"])

        path = Path("models/best.pt")
        if sha256(path.read_bytes()).hexdigest() != MODEL_HASH:
            raise ValueError("Проверьте веса")
        self.model = YOLO(path)
        if list(self.model.names.values()) != CLASSES:
            raise ValueError("Неверные классы")

    def detect(self, im, size=640, conf=0.25, iou=0.5):
        if size < 32 or size % 32 or not 0 < conf <= 1 or not 0 < iou <= 1:
            raise ValueError("Проверьте size, conf, iou")
        if CONFIG["low_memory"]:
            import torch

            torch.set_num_threads(CONFIG["threads"])
        r = self.model.predict(
            im,
            imgsz=size,
            conf=conf,
            iou=iou,
            device="cpu",
            verbose=False,
            rect=False,
            workers=0,
            batch=1,
            cache=False,
        )[0]
        boxes = [
            {"name": CLASSES[int(c)], "score": s, "box": [x, y, u, v]}
            for x, y, u, v, s, c in r.boxes.data.tolist()
        ]
        return boxes, r.speed

    def inspect(self, im, **options):
        cfg = CONFIG | options
        t = perf_counter()
        args = (cfg["size"], min(cfg["conf"], cfg["review"]), cfg["iou"])
        boxes, speed = (
            tiled(self, im, cfg["tile"], *args)
            if cfg.get("tile")
            else self.detect(im, *args)
        )
        annotated = draw(im, boxes)
        return annotated, {
            "model": "YOLO26m",
            "settings": cfg,
            "status": verdict(boxes, cfg["conf"]),
            "boxes": boxes,
            "ms": (perf_counter() - t) * 1000,
            "stages_ms": speed,
        }


def tiles(im, side):
    if side < 128:
        raise ValueError("Минимальный фрагмент 128")

    def starts(length):
        end = max(0, length - side)
        return [*range(0, end, int(side * 0.8)), end]

    for y in starts(im.shape[0]):
        for x in starts(im.shape[1]):
            yield x, y, im[y : y + side, x : x + side]


def tiled(model, im, side, size, conf, iou):
    speed = {}
    boxes = []
    for x, y, patch in tiles(im, side):
        hits, ms = model.detect(patch, size, conf, iou)
        for key, val in ms.items():
            speed[key] = speed.get(key, 0) + val
        for b in hits:
            b["box"] = (np.array(b["box"]) + [x, y, x, y]).tolist()
            boxes.append(b)
    t = perf_counter()
    result = []
    for name in dict.fromkeys(b["name"] for b in boxes):
        group = [b for b in boxes if b["name"] == name]
        if not group:
            continue
        xywh = [[x, y, u - x, v - y] for x, y, u, v in (b["box"] for b in group)]
        for i in cv.dnn.NMSBoxes(xywh, [b["score"] for b in group], 0.0, iou):
            result.append(group[i])
    speed["postprocess"] += (perf_counter() - t) * 1000
    return sorted(result, key=lambda b: -b["score"]), speed
