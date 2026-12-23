"""Consolidate completed runs, preserving the per-image JSONL files."""

import csv
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from aoi import draw, png, read, table
from scripts.download_v2 import DIGEST, WEIGHTS
from scripts.evaluate import FILES, MAP, match, measure
from scripts.figures_v2 import ROOT, F, colors, finish, plt


def latency(records):
    values = [r["ms"] for r in records]
    return {
        "mean_ms": np.mean(values),
        "median_ms": np.median(values),
        "p95_ms": np.percentile(values, 95),
        "std_ms": np.std(values),
        "peak_mib": max(r.get("peak", r.get("peak_mib")) for r in records),
    }


def load(key):
    return [json.loads(s) for s in (ROOT / (key + ".jsonl")).read_text().splitlines()]


def macro():
    summary = []
    matches = []
    perf = []
    for k, label in enumerate(["640", "800", "960", "Тайлы", "Освещение", "CLAHE"], 1):
        key = f"E{k}"
        records = load(key)
        data = {r["file"]: r for r in records}
        assert sorted(data) == sorted(FILES) and len(records) == 80
        speed = latency(records)
        perf.append(speed | {"label": label})
        for c in MAP.values():
            scores = measure(data, c)
            _, rank, hits = match(data, c)
            if not scores["tp"] + scores["fp"]:
                scores["precision"] = "N/A"
            summary.append(
                dict(
                    id=key,
                    model="YOLO26m",
                    source="pcb_solder",
                    level="box",
                    input=label,
                    n=80,
                    **scores,
                    **speed,
                    candidates=len(rank),
                    matches=int(hits.sum()),
                )
            )
            for f, item in data.items():
                tp = sum(
                    int(h)
                    for (file, b), h in zip(rank, hits)
                    if file == f and b["score"] >= 0.25
                )
                gt = sum(g["name"] == c for g in item["gt"])
                fp = (
                    sum(b["name"] == c and b["score"] >= 0.25 for b in item["pred"])
                    - tp
                )
                matches.append(
                    {"id": key, "file": f, "name": c, "tp": tp, "fp": fp, "fn": gt - tp}
                )
            if k == 1:
                f = next(f for f in data if data[f]["gt"][0]["name"] == c)
                im = read("datasets/images/" + f)
                png(
                    F / (c + ".png"),
                    np.hstack(
                        [
                            im,
                            draw(im, data[f]["gt"], (240, 130, 0)),
                            draw(
                                im, [b for b in data[f]["pred"] if b["score"] >= 0.25]
                            ),
                        ]
                    ),
                )
    table(ROOT / "macro_matches.csv", matches)
    _fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    x = np.arange(len(perf))
    for i, k in enumerate(["mean_ms", "median_ms", "p95_ms"]):
        bars = axes[0].bar(
            x + i * 0.25,
            [r[k] for r in perf],
            0.25,
            label=["Среднее", "Медиана", "P95"][i],
            color=colors[i],
        )
        axes[0].bar_label(bars, fmt="%.0f", fontsize=8)
    axes[0].set_ylabel("Время, мс")
    axes[0].legend()
    axes[0].margins(y=0.18)
    axes[1].bar_label(
        axes[1].bar(x + 0.25, [r["peak_mib"] for r in perf], color=colors[0]),
        fmt="%.0f",
    )
    axes[1].set_ylabel("Пик процесса, МиБ")
    for a in axes:
        a.set_xticks(x + 0.25, [r["label"] for r in perf])
    finish(
        "speed",
        "Задержка и память • YOLO26m CPU • Linux",
        "pcb_solder • 80 фото на режим • сбор от 0,001 • NMS 0,50",
    )
    return summary


def run():
    rows = macro()
    base = {m: load(m) for m in ["YOLO26m", "Assembly"]}
    with (ROOT / "roi.csv").open() as stream:
        for row in csv.DictReader(stream):
            m = row["model"]
            pts = [x for x in base.get(m, []) if x["source"] == "dataset_v4"]
            rows.append(
                dict(
                    id={"Assembly": "E8", "Both": "E9", "YOLO26m": "E7"}[m],
                    source="dataset_v4",
                    level="ROI",
                    input=640,
                    n=138,
                    **row,
                    **(latency(pts) if pts else {}),
                )
            )
    for src in ["shifted_component", "416x416", "image"]:
        items = [x for x in base["YOLO26m"] if x["source"] == src]
        assert len(items) == (57 if src == "shifted_component" else 60)
        hits = sum(any(b["name"] == src for b in r["boxes"]) for r in items)
        extra = (
            {"tp": hits, "fn": len(items) - hits, "recall": hits / len(items)}
            if src == "shifted_component"
            else {}
        )
        rows.append(
            dict(
                id="external",
                source=src,
                model="YOLO26m",
                level="ROI",
                input=640,
                n=len(items),
                signals=sum(bool(r["boxes"]) for r in items),
                **extra,
                **latency(items),
            )
        )
    keys = dict.fromkeys(k for r in rows for k in r)
    table(
        ROOT / "experiments_summary.csv",
        [{k: r.get(k, "N/A") for k in keys} for r in rows],
    )
    (ROOT / "assembly.json").write_text(
        json.dumps(
            {
                "source": WEIGHTS,
                "sha256": DIGEST,
                "version": version("onnxruntime"),
                "size": 640,
                "nms": 0.5,
                "threshold": 0.25,
                "classes": ["missing", "bridge", "misaligned", "tombstone"],
                "bytes": Path("models/assembly.onnx").stat().st_size,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
