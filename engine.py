import ast
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from aoi import CONFIG, OUT, Detector, draw, tiled
from scripts.download_v2 import DIGEST
from scripts.evaluate import overlap

ROOT = OUT / "experiments_v2"


def prepare(im, mode):
    if mode == "raw":
        return im
    lab = cv.cvtColor(im, cv.COLOR_BGR2LAB)
    l = lab[:, :, 0]
    if mode == "CLAHE":
        lab[:, :, 0] = cv.createCLAHE(2, (8, 8)).apply(l)
    else:
        lab[:, :, 0] = cv.divide(l, cv.GaussianBlur(l, (0, 0), 25), scale=140)
    return cv.cvtColor(lab, cv.COLOR_LAB2BGR)


NAMES = ["missing", "bridge", "misaligned", "tombstone"]
CANON = {
    "missing": "missing_component",
    "bridge": "solder_bridge",
    "shift": "shifted_component",
}


class Assembly:
    def __init__(self):
        import onnxruntime as rt

        path = Path("models/assembly.onnx")
        if sha256(path.read_bytes()).hexdigest() != DIGEST:
            raise ValueError("ONNX checksum")
        opts = rt.SessionOptions()
        opts.intra_op_num_threads = CONFIG["threads"]
        opts.inter_op_num_threads = 1
        self.session = rt.InferenceSession(
            str(path), opts, providers=["CPUExecutionProvider"]
        )
        if ast.literal_eval(
            self.session.get_modelmeta().custom_metadata_map["names"]
        ) != dict(enumerate(NAMES)):
            raise ValueError("ONNX classes")

    def detect(self, im, size=640, conf=0.25, iou=0.5):
        h, w = im.shape[:2]
        scale = 640 / max(w, h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        left, top = (640 - nw) // 2, (640 - nh) // 2
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[top : top + nh, left : left + nw] = cv.resize(im, (nw, nh))
        tensor = cv.dnn.blobFromImage(canvas, 1 / 255, swapRB=True)
        raw = self.session.run(None, {self.session.get_inputs()[0].name: tensor})[0][
            0
        ].T
        cls = raw[:, 4:].argmax(1)
        scores = raw[:, 4:].max(1)
        result = []
        for k, name in enumerate(NAMES):
            mask = (cls == k) & (scores >= conf)
            if not mask.any():
                continue
            rect = raw[mask, :4].copy()
            rect[:, :2] -= rect[:, 2:] / 2
            for idx in cv.dnn.NMSBoxes(rect.tolist(), scores[mask].tolist(), 0.0, iou):
                x, y, a, b = rect[idx]
                box = np.clip(
                    (np.array([x, y, x + a, y + b]) - [left, top, left, top]) / scale,
                    0,
                    [w, h, w, h],
                ).tolist()
                if box[2] > box[0] and box[3] > box[1]:
                    result.append(
                        {
                            "name": CANON.get(name, name),
                            "original": name,
                            "score": float(scores[mask][idx]),
                            "box": box,
                        }
                    )
        return result, {"postprocess": 0}


def merge(boxes, iou):
    # Prefer the first detector at equal decision level, retaining all evidence.
    kept = []
    for b in sorted(boxes, key=lambda x: x["status"] != "FAIL"):
        other = next(
            (
                x
                for x in kept
                if x["name"] == b["name"] and overlap(x["box"], b["box"]) >= iou
            ),
            None,
        )
        if other is None:
            kept.append(b.copy())
        else:
            other.setdefault("also", []).append(b)
    return kept


class Engine:
    def __init__(self):
        self.models = {}

    def inspect(self, im, model="YOLO26m", tomb=False, mode="raw", tile=0, **options):
        t = perf_counter()
        cfg = CONFIG | options
        if not 0 < cfg["conf"] <= 1 or not 0 < cfg["iou"] <= 1:
            raise ValueError("conf, iou ∈ (0,1]")
        active = ["YOLO26m", "Assembly"] if model == "Both" else [model]
        if tomb and "Assembly" not in active:
            active.append("Assembly")
        self.models = {k: v for k, v in self.models.items() if k in active}
        x = prepare(im, mode)
        boxes = []
        times = {}
        for key in active:
            start = perf_counter()
            if key not in self.models:
                self.models[key] = (Detector if key == "YOLO26m" else Assembly)()
            backend = self.models[key]
            args = (
                cfg["size"] if key == "YOLO26m" else 640,
                min(cfg["review"], cfg["conf"]),
                cfg["iou"],
            )
            found, _ = (
                tiled(backend, x, tile, *args) if tile else backend.detect(x, *args)
            )
            times[key] = 1000 * (perf_counter() - start)
            for b in found:
                if key == "Assembly":
                    if b["name"] == "tombstone" and not tomb:
                        continue
                    if model == "YOLO26m" and b["name"] != "tombstone":
                        continue
                status = (
                    "FAIL"
                    if b["score"] >= cfg["conf"] and b["name"] != "tombstone"
                    else "REVIEW REQUIRED"
                )
                boxes.append(
                    b
                    | {
                        "original": b.get("original", b["name"]),
                        "method": key,
                        "ms": times[key],
                        "status": status,
                    }
                )
        boxes = merge(boxes, cfg["iou"])
        status = (
            "FAIL"
            if any(b["status"] == "FAIL" for b in boxes)
            else "REVIEW REQUIRED"
            if boxes
            else "NO DEFECTS DETECTED"
        )
        out = draw(im, boxes)
        return out, {
            "model": model,
            "settings": cfg | {"tomb": tomb, "mode": mode, "tile": tile},
            "boxes": boxes,
            "status": status,
            "ms": 1000 * (perf_counter() - t),
            "methods_ms": times,
        }
