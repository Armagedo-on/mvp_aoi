"""Full-board inspection. All coordinates refer to the unscaled photograph."""

import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from aoi import CONFIG, read
from scripts.download_v3 import ANY, FINE

ROOT = Path("outputs/v3")


def voc(path):
    return [
        {
            "id": o.findtext("name"),
            "name": "component",
            "rotated": o.findtext("rotated") == "1",
            "box": [
                int(o.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")
            ],
        }
        for o in ET.parse(path).findall("object")
    ]


def crop(im, b, margin=0.25):
    x, y, u, v = b["box"]
    h, w = im.shape[:2]
    dx, dy = (u - x) * margin, (v - y) * margin
    return im[
        max(0, int(y - dy)) : min(h, int(np.ceil(v + dy))),
        max(0, int(x - dx)) : min(w, int(np.ceil(u + dx))),
    ]


def render(im, boxes):
    out = im.copy()
    for b in boxes:
        x, y, u, v = map(round, b["box"])
        color = (0, 150, 255) if b["name"] == "anomaly" else (100, 245, 65)
        cv.rectangle(out, (x, y), (u, v), color, max(1, im.shape[1] // 900))
    return out


class Locator:
    def __init__(self, fine=False):
        from ultralytics import YOLO

        self.method = "fine" if fine else "any"
        path = Path("models") / (self.method + "_best.pt")
        if sha256(path.read_bytes()).hexdigest() != (FINE if fine else ANY):
            raise ValueError("Invalid checkpoint")
        self.model = YOLO(path)
        self.names = self.model.names

    def locate(self, im, confidence=0.2):
        import torch

        t = perf_counter()
        torch.set_num_threads(CONFIG["threads"])
        r = self.model.predict(
            im,
            imgsz=1024,
            device="cpu",
            conf=confidence,
            max_det=1000,
            verbose=False,
            workers=0,
            batch=1,
        )[0]
        det = r.boxes.data.tolist()
        if det and self.method == "any":
            from torchvision.ops import nms

            det = [det[i] for i in nms(r.boxes.xyxy, r.boxes.conf, 0.5).tolist()]
        boxes = [
            {
                "box": [x, y, u, v],
                "score": s,
                "name": self.names[int(c)],
                "method": self.method,
                "status": "NOT INSPECTED",
            }
            for x, y, u, v, s, c in det
            if u > x and v > y
        ]
        return {
            "boxes": boxes,
            "status": "NOT INSPECTED",
            "ms": (perf_counter() - t) * 1000,
            "method": self.method,
        }


def inspect_reference(ref, im, expected=None):
    from scripts.reference import register

    t = perf_counter()
    cv.setNumThreads(CONFIG["threads"])
    aligned, r = register(ref, im)
    if aligned is None:
        r.update(status="NOT INSPECTED", ms=(perf_counter() - t) * 1000)
        return None, None, r

    def gray(a):
        return cv.GaussianBlur(cv.cvtColor(a, cv.COLOR_BGR2GRAY), (5, 5), 0)

    a, b = gray(ref), gray(aligned)
    h, w = a.shape
    mask = cv.warpPerspective(
        np.full(im.shape[:2], 255, np.uint8), np.array(r["homography"]), (w, h)
    )
    # Match global brightness and contrast on valid pixels only.
    ma, sa = cv.meanStdDev(a, mask=mask)
    mb, sb = cv.meanStdDev(b, mask=mask)
    gain = float(np.clip(sa[0, 0] / max(sb[0, 0], 1), 0.6, 1.6))
    b = cv.addWeighted(b, gain, b, 0, float(ma[0, 0] - gain * mb[0, 0]))
    diff = cv.absdiff(a, b)
    diff[mask < 255] = 0
    checks = []
    if expected is not None:
        for i, obj in enumerate(expected):
            x, y, u, v = map(round, obj["box"])
            if not (0 <= x < u <= w and 0 <= y < v <= h):
                raise ValueError("ROI outside reference")
            item = {"id": obj.get("id", str(i)), "box": [x, y, u, v]}
            template = a[y:v, x:u]
            if mask[y:v, x:u].min() < 255 or template.std() < 4:
                checks.append(item | {"status": "NOT INSPECTED"})
                continue
            dx, dy = max(3, round(0.16 * (u - x))), max(3, round(0.16 * (v - y)))
            x0, y0 = max(x - dx, 0), max(y - dy, 0)
            search = b[y0 : v + dy, x0 : u + dx]
            _, ncc, _, (px, py) = cv.minMaxLoc(
                cv.matchTemplate(search, template, cv.TM_CCOEFF_NORMED)
            )
            sx, sy = x0 + px - x, y0 + py - y
            changed = float(np.mean(diff[y:v, x:u] > 40))
            moved = max(abs(sx) / (u - x), abs(sy) / (v - y)) > 0.10 and ncc > 0.80
            flag = ncc < 0.65 or changed > 0.22 or moved
            item.update(
                ncc=ncc,
                delta=[sx, sy],
                changed=changed,
                status="REVIEW REQUIRED" if flag else "NO SIGNAL",
            )
            checks.append(item)
            if flag:
                r["boxes"].append(dict(name="anomaly", **item))
    else:
        changes = cv.morphologyEx(
            (diff > 55).astype("uint8"), cv.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        changes = cv.morphologyEx(changes, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        for c in cv.findContours(changes, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            if cv.contourArea(c) > max(50, h * w * 0.00025):
                x, y, bw, bh = cv.boundingRect(c)
                r["boxes"].append({"name": "anomaly", "box": [x, y, x + bw, y + bh]})
    r.update(
        checks=checks,
        reason="reference coordinates",
        status="REVIEW REQUIRED"
        if r["boxes"] or any(c["status"] == "NOT INSPECTED" for c in checks)
        else "NO SIGNAL"
        if expected != []
        else "NOT INSPECTED",
        ms=(perf_counter() - t) * 1000,
    )
    return aligned, diff, r


def process(photo, mode, ref_path=None, xml=None):
    t = perf_counter()
    im = read(photo)
    views = {"Проверяемая плата": im}
    if mode == 2:
        if not ref_path:
            raise ValueError("Выберите эталон")
        ref = read(ref_path)
        views["Эталон"] = ref
        expected = voc(xml) if xml else None
        aligned, diff, result = inspect_reference(ref, im, expected)
        if aligned is not None:
            views["Совмещение"] = aligned
            views["Карта различий"] = cv.applyColorMap(diff, cv.COLORMAP_INFERNO)
            views["Результат"] = render(aligned, result["boxes"])
        result.update(
            reference=str(ref_path),
            xml=str(xml) if xml else None,
            method="ORB + NCC" if xml else "ORB + difference",
        )
    else:
        result = Locator(fine=mode == 1).locate(im)
        views["Результат"] = render(im, result["boxes"])
    result.update(file=str(photo), total_ms=(perf_counter() - t) * 1000)
    return views, result
