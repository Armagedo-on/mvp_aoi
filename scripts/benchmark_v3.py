"""Research only. Measure sequential CPU inference on one whole board."""

import json
import sys
import time

import cv2 as cv

from aoi import read, table
from board import ROOT, Locator, crop, render
from engine import Assembly
from scripts.download_v3 import files
from scripts.study import peak


def run(photo):
    pad = json.loads((ROOT / "margin.json").read_text())["pad"]
    threshold = json.loads((ROOT / "frozen.json").read_text())["threshold"]
    start = time.perf_counter()
    im = read(photo)
    result = Locator().locate(im)
    model = Assembly()
    rows = []
    flagged = []
    for i, b in enumerate(result["boxes"]):
        patch = crop(im, b, pad)
        t = time.perf_counter()
        hits, _ = model.detect(patch, 640, 0.05, 0.5)
        ms = 1000 * (time.perf_counter() - t)
        s = max((x["score"] for x in hits if x["name"] == "tombstone"), default=0)
        if s >= threshold:
            flagged.append(b | {"name": "anomaly"})
        rows.append(
            {
                "index": i,
                "box": b["box"],
                "height": patch.shape[0],
                "width": patch.shape[1],
                "confidence": b["score"],
                "tombstone": s,
                "review": s >= threshold,
                "ms": ms,
            }
        )
    cv.imwrite(str(ROOT / "research.jpg"), render(im, flagged))
    data = {
        "file": photo,
        "count": len(rows),
        "signals": len(flagged),
        "pad": pad,
        "threshold": threshold,
        "loc_ms": result["ms"],
        "roi_ms": sum(x["ms"] for x in rows) / len(rows) if rows else None,
        "total_ms": 1000 * (time.perf_counter() - start),
        "peak_mib": peak(),
    }
    table(
        ROOT / "research.csv",
        rows,
        ["index", "box", "height", "width", "confidence", "tombstone", "review", "ms"],
    )
    print(data)
    (ROOT / "benchmark.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    run(
        sys.argv[1]
        if len(sys.argv) > 1
        else "datasets/boards/images/" + files("boards")[0]
    )
