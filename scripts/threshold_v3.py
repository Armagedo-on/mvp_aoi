import json
import time
from pathlib import Path

import numpy as np

from aoi import read, table
from engine import Assembly
from scripts.study import peak

OUT = Path("outputs/v3")


def metrics(rows, t):
    tp = fp = fn = tn = healthy = 0
    for r in rows:
        yes = r["score"] >= t
        gt = r["label"] == "tombstone"
        tp += int(yes and gt)
        fp += int(yes and not gt)
        fn += int(not yes and gt)
        tn += int(not yes and not gt)
        healthy += int(yes and r["label"] == "ok")
    recall = tp / (tp + fn)
    spec = tn / (tn + fp)
    return {
        "threshold": t,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "specificity": spec,
        "fpr": 1 - spec,
        "balanced": (spec + recall) / 2,
        "healthy": healthy,
        "other": fp - healthy,
    }


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    model = Assembly()
    manifest = json.loads(Path("outputs/experiments_v2/dataset_v4.json").read_text())
    for split, n in [("val", 137), ("test", 138)]:
        rows = []
        for r in manifest:
            if r["split"] != split:
                continue
            im = read(r["image_path"])
            t = time.perf_counter()
            boxes, _ = model.detect(im, 640, 0.05, 0.5)
            rows.append(
                {
                    "file": r["image_path"],
                    "label": r["image_label"],
                    "score": max(
                        (b["score"] for b in boxes if b["name"] == "tombstone"),
                        default=0,
                    ),
                    "ms": 1000 * (time.perf_counter() - t),
                    "peak": peak(),
                }
            )
        assert len(rows) == n
        table(OUT / (split + ".csv"), rows)
        if split == "val":
            curve = [metrics(rows, i / 100) for i in range(5, 100)]
            table(OUT / "curve.csv", curve)
            best = max(curve, key=lambda r: (r["f1"], -r["fp"], r["threshold"]))
            (OUT / "frozen.json").write_text(json.dumps(best, indent=2))
            print(best, flush=True)
        else:
            threshold = json.loads((OUT / "frozen.json").read_text())["threshold"]
            results = [metrics(rows, t) for t in [0.25, threshold]]
            table(OUT / "comparison.csv", results)
            print(results, np.mean([r["ms"] for r in rows]), peak())


if __name__ == "__main__":
    run()
