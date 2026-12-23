import csv
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aoi import CONFIG, OUT, draw, png, read
from scripts.evaluate import MAP, MET, match

P = OUT / "plots"


def finish(name):
    plt.tight_layout()
    plt.savefig(P / (name + ".png"), dpi=200)
    plt.close()


def generate():
    P.mkdir(exist_ok=True, parents=True)
    rows = json.loads((MET / "metrics.json").read_text())["classes"][:2]
    data = json.loads((MET / "records.json").read_text())
    labels = list(MAP.values())
    _fig, ax = plt.subplots()
    ax.bar(labels, [r["objects"] for r in rows], color="#14857b")
    ax.set_title("Размеченные объекты • test")
    finish("distribution")
    _fig, ax = plt.subplots(figsize=(8, 4))
    for i, k in enumerate(["precision", "recall", "f1"]):
        x = np.arange(2) + 0.22 * (i - 1)
        ax.bar(x, [r[k] for r in rows], width=0.2, label=k)
        for a, r in zip(x, rows):
            ax.text(a, r[k] + 0.02, f"{r[k]:.2f}", ha="center")
    ax.set_xticks(range(2), labels)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("IoU ≥ 0.50  •  confidence ≥ 0.25  •  0 при пустом знаменателе")
    finish("metrics")
    _fig, ax = plt.subplots()
    for name in labels:
        n, rank, hits = match(data, name)
        if rank:
            ax.plot(
                hits.cumsum() / n,
                hits.cumsum() / np.arange(1, len(rank) + 1),
                "o-",
                label=name,
            )
    ax.set(
        xlim=(-0.05, 1),
        ylim=(-0.05, 1),
        xlabel="Recall",
        ylabel="Precision",
        title="PR при IoU ≥ 0.50 • для insufficient_solder нет точек",
    )
    ax.legend()
    finish("pr")
    timings = list(csv.DictReader((MET / "timings.csv").open()))
    for size in ["640", "960", "tile"]:
        plt.plot(
            [float(r["total"]) for r in timings if r["size"] == size], ".-", label=size
        )
    plt.xlabel("Номер прогона после прогрева")
    plt.ylabel("Инспекция, мс")
    plt.legend()
    finish("latency")
    counts = json.loads((MET / "crops.json").read_text())
    cm = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
    plt.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(
            j, i, str(v), color="white" if v > 25 else "black", ha="center", fontsize=18
        )
    plt.xticks([0, 1], ["Нет сигнала", "solder_bridge"])
    plt.yticks([0, 1], ["normal", "short"])
    plt.title("Фрагменты пайки • строки — разметка, столбцы — модель")
    finish("crops_matrix")
    for name in labels:
        f, r = next((f, r) for f, r in data.items() if r["gt"][0]["name"] == name)
        im = read("datasets/images/" + f)
        gt = draw(im, r["gt"], (100, 250, 80))
        pred = draw(im, [b for b in r["pred"] if b["score"] >= CONFIG["conf"]])
        folder = OUT / "comparisons" / name
        png(folder / "gt.png", gt)
        png(folder / "pred.png", pred)
        shutil.copyfile("datasets/images/" + f, folder / f)
        png(folder / "comparison.png", np.hstack([gt, pred]))


if __name__ == "__main__":
    generate()
