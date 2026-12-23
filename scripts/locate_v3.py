import csv
import json
from pathlib import Path

import cv2 as cv

from aoi import read, table
from board import ROOT, Locator, crop, render, voc
from scripts.download_v3 import files
from scripts.evaluate import match
from scripts.study import peak


def labels(p, im):
    if p.parent.name == "nano":
        return voc(p.with_suffix(".xml"))
    h, w = im.shape[:2]
    result = []
    for line in (
        (p.parent.parent / "labels" / p.with_suffix(".txt").name)
        .read_text()
        .splitlines()
    ):
        c, x, y, a, b = map(float, line.split())
        result.append(
            {
                "name": "component",
                "category": int(c),
                "box": [
                    (x - a / 2) * w,
                    (y - b / 2) * h,
                    (x + a / 2) * w,
                    (y + b / 2) * h,
                ],
            }
        )
    return result


def run(fine=False):
    model = Locator(fine)
    out = ROOT / model.method
    out.mkdir(exist_ok=True, parents=True)
    (out / "names.json").write_text(json.dumps(model.names))
    log = []
    for group, paths in [
        ("native", list(Path("datasets/v3").glob("*.jpg"))),
        ("nano", list(Path("datasets/nano").glob("*.jpg"))),
        ("external", [Path("datasets/boards/images") / f for f in files("boards")]),
    ]:
        data = {}
        for p in sorted(paths):
            im = read(p)
            result = model.locate(im)
            boxes = result["boxes"]
            rec = {
                "group": group,
                "file": p.as_posix(),
                "count": len(boxes),
                "ms": result["ms"],
                "peak": peak(),
            }
            if group != "native":
                gt = labels(p, im)
                data[p.name] = {
                    "gt": gt,
                    "pred": [b | {"name": "component"} for b in boxes],
                }
                n, rank, hits = match({p.name: data[p.name]}, "component")
                tp = int(hits.sum())
                rec.update(gt=n, tp=tp, fp=len(rank) - tp, fn=n - tp)
            elif not fine:
                with (ROOT / "original" / (p.stem + "_detections.csv")).open() as f:
                    rec.update(author=len(list(csv.DictReader(f))))
            log.append(rec)
            print(rec, flush=True)
            (out / (p.stem + ".json")).write_text(json.dumps(result, indent=2))
            cv.imwrite(str(out / (p.stem + ".jpg")), render(im, boxes))
            if p.name == "1.jpg":
                folder = out / "roi"
                folder.mkdir(exist_ok=True)
                for i, b in enumerate(boxes):
                    cv.imwrite(str(folder / f"{i}.png"), crop(im, b))
        if data:
            (out / (group + "_gt_pred.json")).write_text(json.dumps(data))
    table(out / "timing.csv", log, list(dict.fromkeys(k for r in log for k in r)))


if __name__ == "__main__":
    import sys

    run("--fine" in sys.argv)
