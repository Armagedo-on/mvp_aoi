import json
from time import perf_counter

import numpy as np
import psutil

from aoi import OUT, Detector, read, table
from scripts.check_environment import environment


def benchmark():
    root = OUT / "metrics"
    root.mkdir(exist_ok=True, parents=True)
    im = read("datasets/mostly-ok.png")
    t = perf_counter()
    model = Detector()
    info = {
        "environment": environment(),
        "model": "YOLO26m torch CPU batch 1",
        "file": "mostly-ok.png",
        "load_ms": (perf_counter() - t) * 1000,
        "warmup": 3,
    }
    rows = []
    for size in (640, 960, "tile"):
        for i in range(-3, 15):
            _, result = (
                model.inspect(im, size=640, tile=800)
                if size == "tile"
                else model.inspect(im, size=size)
            )
            if i >= 0:
                rows.append(
                    dict(
                        size=size,
                        run=i,
                        total=result["ms"],
                        **result["stages_ms"],
                        rss_mib=psutil.Process().memory_info().rss / 2**20,
                    )
                )
        group = rows[-15:]
        info[size] = {
            k: dict(
                zip(
                    ["mean", "median", "p95"],
                    [np.mean(vals), *np.percentile(vals, [50, 95])],
                )
            )
            for k in group[0]
            if k not in ("size", "run")
            for vals in [[r[k] for r in group]]
        }
    table(root / "timings.csv", rows)
    (root / "benchmark.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    benchmark()
