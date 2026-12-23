import json
from pathlib import Path

import numpy as np

from aoi import CLASSES, CONFIG, OUT, TARGETS, Detector, read, table
from scripts.download_assets import DATA, FILES

MAP = {1: "excess_solder", 4: "insufficient_solder"}
MET = OUT / "metrics"


def truth(file, im):
    rows = []
    for line in (
        (Path("datasets/labels") / (Path(file).stem + ".txt")).read_text().splitlines()
    ):
        cls, *coords = line.split()
        points = np.array(coords, float).reshape(-1, 2) * im.shape[1::-1]
        rows.append({"name": MAP[int(cls)], "box": [*points.min(0), *points.max(0)]})
    return rows


def overlap(a, b):
    x, y, u, v = a
    i, j, k, l = b
    area = max(0, min(u, k) - max(x, i)) * max(0, min(v, l) - max(y, j))
    union = (u - x) * (v - y) + (k - i) * (l - j) - area
    return area / union if union > 0 else 0


def match(records, name, threshold=0.5):
    gt = {
        f: [g["box"] for g in r["gt"] if g["name"] == name] for f, r in records.items()
    }
    count = sum(map(len, gt.values()))
    ranked = sorted(
        [(f, b) for f, r in records.items() for b in r["pred"] if b["name"] == name],
        key=lambda t: -t[1]["score"],
    )
    hits = []
    for file, b in ranked:
        boxes = gt[file]
        scores = [overlap(b["box"], g) for g in boxes]
        ok = bool(scores and max(scores) >= threshold)
        if ok:
            boxes.pop(int(np.argmax(scores)))
        hits.append(ok)
    return count, ranked, np.array(hits, bool)


def stats(tp, fp, fn):
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def measure(records, name):
    aps = []
    for level in range(50, 96, 5):
        n, rank, hits = match(records, name, level / 100)
        if not n:
            raise ValueError(name)
        p = hits.cumsum() / np.arange(1, len(hits) + 1)
        r = hits.cumsum() / n
        aps.append(float(np.mean([p[r >= t / 100].max(initial=0) for t in range(101)])))
        if level == 50:
            k = sum(b["score"] >= CONFIG["conf"] for _, b in rank)
            tp = int(hits[:k].sum())
            result = stats(tp, k - tp, n - tp)
    return dict(
        name=name,
        images=sum(
            any(g["name"] == name for g in item["gt"]) for item in records.values()
        ),
        objects=n,
        **result,
        ap50=aps[0],
        ap5095=float(np.mean(aps)),
    )


def evaluate():
    MET.mkdir(exist_ok=True, parents=True)
    m = Detector()
    records = {}
    for f in FILES:
        im = read("datasets/images/" + f)
        boxes, _ = m.detect(im, CONFIG["size"], 0.001, CONFIG["iou"])
        records[f] = {"gt": truth(f, im), "pred": boxes}
    (MET / "records.json").write_text(json.dumps(records))
    rows = [measure(records, c) for c in MAP.values()]

    def total(k):
        return sum(r[k] for r in rows)

    summary = dict(
        images=len(records),
        objects=total("objects"),
        **stats(*(total(k) for k in ["tp", "fp", "fn"])),
        map50=total("ap50") / len(rows),
        map5095=total("ap5095") / len(rows),
    )
    for c in dict.fromkeys(CLASSES + TARGETS):
        if c not in MAP.values():
            rows.append({k: c if k == "name" else "N/A" for k in rows[0]})
    table(MET / "metrics.csv", [summary])
    table(MET / "per_class_metrics.csv", rows)
    (MET / "metrics.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "classes": rows,
                "files": FILES,
                "source": DATA,
                "split": "test",
                "seed": 42,
                "selection": "all original exc_solder and poor_solder",
                "config": CONFIG,
                "ap_floor": 0.001,
            },
            indent=2,
        )
    )
    print(summary)


if __name__ == "__main__":
    evaluate()
