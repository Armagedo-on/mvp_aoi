"""Research-only test: a component proposal inside a labelled crop is not a board-level detection."""

import json
import time
from pathlib import Path
from statistics import mean

from aoi import read, table
from board import ROOT, Locator, crop
from engine import Assembly
from scripts.study import peak
from scripts.threshold_v3 import metrics


def run():
    locator = Locator()
    rows = []
    for r in json.loads(Path("outputs/experiments_v2/dataset_v4.json").read_text()):
        im = read(r["image_path"])
        res = locator.locate(im)
        rows.append(
            {
                "file": r["image_path"],
                "label": r["image_label"],
                "split": r["split"],
                "loc_ms": res["ms"],
                "proposal": max(res["boxes"], key=lambda b: b["score"], default=None),
            }
        )
    (ROOT / "proposals.json").write_text(json.dumps(rows))
    del locator
    model = Assembly()
    threshold = json.loads((ROOT / "frozen.json").read_text())["threshold"]

    def evaluate(split, pad):
        output = []
        for r in rows:
            if r["split"] != split:
                continue
            b = r["proposal"]
            score = 0
            ms = None
            if b:
                patch = crop(read(r["file"]), b, pad)
                t = time.perf_counter()
                hits, _ = model.detect(patch, 640, 0.05, 0.5)
                ms = 1000 * (time.perf_counter() - t)
                score = max(
                    (x["score"] for x in hits if x["name"] == "tombstone"), default=0
                )
            output.append(r | {"score": score, "cls_ms": ms})
        (ROOT / f"cascade_{split}_{pad}.json").write_text(json.dumps(output))
        return metrics(output, threshold) | {
            "pad": pad,
            "split": split,
            "proposed": sum(bool(x["proposal"]) for x in output),
            "tomb_proposed": sum(
                bool(x["proposal"]) and x["label"] == "tombstone" for x in output
            ),
            "avg_ms": mean(x["cls_ms"] for x in output if x["proposal"]),
            "peak": peak(),
        }

    results = [evaluate("val", p) for p in [0.10, 0.25, 0.50]]
    best = max(results, key=lambda r: (r["f1"], -r["fp"]))
    (ROOT / "margin.json").write_text(json.dumps(best))
    results.append(evaluate("test", best["pad"]))
    table(ROOT / "cascade.csv", results)
    print(results)


if __name__ == "__main__":
    run()
