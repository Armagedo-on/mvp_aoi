import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aoi import read
from board import ROOT, crop
from scripts.download_v3 import files

P = ROOT / "plots"
P.mkdir(exist_ok=True)


def load(f):
    return json.loads((ROOT / f).read_text())


def rows(f):
    with (ROOT / f).open() as stream:
        return list(csv.DictReader(stream))


def save(fig, key):
    fig.tight_layout()
    fig.savefig(P / (key + ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def show(ax, im, title):
    ax.imshow(im[:, :, ::-1])
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def bars(ax, labels, values, title):
    b = ax.bar(labels, values, color=["#156b89", "#db7939", "#266859"])
    ax.bar_label(b, fmt="%.2f" if any(type(x) == float for x in values) else "%d")
    ax.set_ylim(0, max(values + [1]) * 1.22)
    ax.set_title(title, fontsize=11)
    ax.spines[["right", "top"]].set_visible(False)


def run():
    fig, axs = plt.subplots(2, 2, figsize=(9, 6))
    for i, g in enumerate(["external", "nano"]):
        for j, m in enumerate(["any", "fine"]):
            data = [r for r in rows(m + "/timing.csv") if r["group"] == g]
            bars(
                axs[i, j],
                ["Найдено", "Пропуск", "Без пары"],
                [sum(int(r[k]) for r in data) for k in ["tp", "fn", "fp"]],
                ["namdayroi", "NanoNets"][i] + " / " + m,
            )
    save(fig, "detect")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    data = rows("curve.csv")
    for ax, keys in zip(axs, [["precision", "recall", "f1"], ["fp", "fn"]]):
        for key in keys:
            ax.plot(
                [float(r["threshold"]) for r in data],
                [float(r[key] or "nan") for r in data],
                label=key.upper(),
            )
        ax.axvline(load("frozen.json")["threshold"], ls=":", color="black")
        ax.set_xlabel("Порог Assembly • validation")
        ax.legend()
    save(fig, "curve")
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    data = rows("comparison.csv")
    for ax, k, title in zip(
        axs, ["healthy", "other"], ["Исправные • 49 ROI", "Другие дефекты • 74 ROI"]
    ):
        bars(ax, [r["threshold"] for r in data], [int(r[k]) for r in data], title)
    save(fig, "errors")
    file = files("boards")[0]
    im = read("datasets/boards/images/" + file)
    fig, axs = plt.subplots(1, 2, figsize=(10, 6))
    show(axs[0], im, "namdayroi • исходный кадр")
    show(axs[1], read(ROOT / "any" / file), "any • рамки модели")
    save(fig, "board")
    fig, axs = plt.subplots(2, 4, figsize=(10, 5))
    boxes = load("fine/" + file[:-4] + ".json")["boxes"]
    seen = set()
    for ax, b in zip(axs.flat, (b for b in boxes if b["name"] not in seen)):
        seen.add(b["name"])
        show(ax, crop(im, b), f"{b['name']}  {b['score']:.2f}")
    for ax in axs.flat:
        ax.axis("off")
    save(fig, "types")
    ref = read("datasets/nano/1.jpg")
    base = ROOT / "pairs/nano"
    aligned = read(base / "aligned.jpg")
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.6))
    for ax, a, label in zip(
        axs.flat,
        [
            ref,
            read("datasets/nano/1.1.jpg"),
            read(base / "map.jpg"),
            read(base / "regions.jpg"),
        ],
        [
            "Эталон",
            "Проверяемая плата",
            "Модуль разности",
            "Сигналы в координатах эталона",
        ],
    ):
        show(ax, a, label)
    save(fig, "pair")
    fig, axs = plt.subplots(2, 4, figsize=(10, 4))
    checks = load("pairs/nano/details.json")["checks"]
    for i, key in enumerate(["53_ac", "47_n", "48_n", "4_b"]):
        c = next(x for x in checks if x["id"] == key)
        show(axs[0, i], crop(ref, c, 0.45), "Эталон • " + key)
        show(
            axs[1, i],
            crop(aligned, c, 0.45),
            c["decision"] + " • NCC {:.2f}".format(c["ncc"]),
        )
    save(fig, "cases")
    if not (ROOT / "benchmark.json").exists():
        return
    d = load("benchmark.json")
    fig, ax = plt.subplots(figsize=(6, 5))
    show(ax, read(ROOT / "research.jpg"), f"any + Assembly • сигналов {d['signals']}")
    save(fig, "research")
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.4))
    pair = rows("pairs.csv")[0]
    bars(
        axs[0],
        ["any", "Каскад", "Эталон"],
        [d["loc_ms"] / 1000, d["total_ms"] / 1000, float(pair["ms"]) / 1000],
        "Время, с",
    )
    bars(
        axs[1],
        ["Каскад", "Эталон"],
        [d["peak_mib"], float(pair["peak"])],
        "Пик процесса, МиБ",
    )
    save(fig, "speed")


if __name__ == "__main__":
    run()
