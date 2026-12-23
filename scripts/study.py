import json
import platform
import sys
import time
from importlib.metadata import version

import numpy as np
import psutil

from aoi import CLASSES, CONFIG, Detector, read, table, tiled
from engine import ROOT, prepare
from scripts.download_assets import DATA, FILES, MODEL_HASH
from scripts.evaluate import MAP, match, measure, truth


def peak():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    m = Detector()
    meta = {
        "config": CONFIG,
        "source": DATA,
        "classes": CLASSES,
        "weights": MODEL_HASH,
        "params": sum(p.numel() for p in m.model.model.parameters()),
        "torch": version("torch"),
        "ultralytics": version("ultralytics"),
        "host": platform.platform(),
        "floor": 0.001,
    }
    (ROOT / "config.json").write_text(json.dumps(meta, indent=2))
    m.detect(read("datasets/mostly-ok.png"))
    rows = []
    for key, size, tile, mode in [
        ("E1", 640, 0, "raw"),
        ("E2", 800, 0, "raw"),
        ("E3", 960, 0, "raw"),
        ("E4", 640, 512, "raw"),
        ("E5", 640, 0, "light"),
        ("E6", 640, 0, "CLAHE"),
    ]:
        data = {}
        with (ROOT / (key + ".jsonl")).open("w") as stream:
            for file in FILES:
                im = read("datasets/images/" + file)
                t = time.perf_counter()
                x = prepare(im, mode)
                boxes, _ = (
                    tiled(m, x, tile, size, 0.001, 0.5)
                    if tile
                    else m.detect(x, size, 0.001, 0.5)
                )
                ms = 1000 * (time.perf_counter() - t)
                item = {
                    "file": file,
                    "gt": truth(file, im),
                    "pred": boxes,
                    "ms": ms,
                    "peak_mib": peak(),
                }
                data[file] = item
                stream.write(json.dumps(item) + "\n")
        times = [r["ms"] for r in data.values()]
        for c in MAP.values():
            scores = measure(data, c)
            if not scores["tp"] + scores["fp"]:
                scores["precision"] = "N/A"
            _, rank, hits = match(data, c)
            rows.append(
                dict(
                    id=key,
                    size=size,
                    tile=tile,
                    mode=mode,
                    **scores,
                    mean=np.mean(times),
                    median=np.median(times),
                    p95=np.percentile(times, 95),
                    std=np.std(times),
                    peak=peak(),
                    candidates=len(rank),
                    matches=int(hits.sum()),
                )
            )
        table(ROOT / "experiments_summary.csv", rows)
        print(key, rows[-2:], flush=True)


if __name__ == "__main__":
    run()
