import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aoi import draw, read, table
from engine import ROOT
from scripts.evaluate import stats

P = ROOT / "plots"
F = ROOT / "report_figures"
for folder in [P, F]:
    folder.mkdir(exist_ok=True, parents=True)
classes = ["missing_component", "solder_bridge", "shifted_component", "tombstone"]
names = ["Отсутствие", "Перемычка", "Смещение", "Надгробие"]
models = ["YOLO26m", "Assembly", "Both"]
colors = ["#197f81", "#e27c34", "#344d83"]
subtitle = "SMT v4 • 138 ROI, включая 49 исправных • confidence ≥ 0,25 • NMS 0,50"


def finish(key, title, desc=subtitle):
    plt.suptitle(title + "\n" + desc, fontsize=12)
    plt.tight_layout()
    plt.savefig(P / (key + ".png"), dpi=180)
    plt.close()


def signal(row, name):
    return any(b["name"] == name for b in row["boxes"])


def binary(rows, c):
    pos = [r for r in rows if r["gt"] == c]
    neg = [r for r in rows if r["gt"] != c]
    tp = sum(signal(r, c) for r in pos)
    fp = sum(signal(r, c) for r in neg)
    counts = stats(tp, fp, len(pos) - tp)
    if not tp + fp:
        counts["precision"] = "N/A"
    return dict(
        **counts,
        tn=len(neg) - fp,
        false_ok=sum(signal(r, c) for r in neg if r["gt"] == "ok"),
    )


def panel(r, c, tag, file):
    im = read(r["file"])
    hits = [b for b in r["boxes"] if b["name"] == c]
    color = {
        "TP": (45, 180, 35),
        "FN": (40, 40, 230),
        "FP": (0, 125, 255),
        "TN": (160, 160, 160),
    }[tag]
    marked = draw(im, hits, color)
    if hits:
        x, y, u, v = map(round, max(hits, key=lambda b: b["score"])["box"])
        zoom = im[max(y - 14, 0) : v + 14, max(x - 14, 0) : u + 14]
    else:
        zoom = im
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
    for ax, img, title in zip(
        axes,
        [im, marked, zoom],
        [
            "GT • " + r["gt"],
            c + " • " + tag,
            "Фрагмент сигнала" if hits else "Нет сигнала",
        ],
    ):
        ax.imshow(img[:, :, ::-1])
        ax.axis("off")
        ax.set_title(
            title, color="#235ac5" if ax == axes[0] else "#" + bytes(color[::-1]).hex()
        )
    fig.suptitle("Assembly ONNX • " + r["file"].split("/")[-1] + " • confidence ≥ 0,25")
    fig.text(
        0.5,
        0.015,
        "Метка относится ко всему ROI. Совпадение класса не подтверждает положение рамки.",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(F / (file + ".jpg"), dpi=155)
    plt.close()


def comparison():
    raw = {
        m: [json.loads(s) for s in (ROOT / (m + ".jsonl")).read_text().splitlines()]
        for m in models[:2]
    }
    data = {
        m: [r for r in rows if r["source"] == "dataset_v4"] for m, rows in raw.items()
    }
    assert len(data["Assembly"]) == 138 and [r["file"] for r in data["Assembly"]] == [
        r["file"] for r in data["YOLO26m"]
    ]
    data["Both"] = [
        a | {"boxes": a["boxes"] + b["boxes"]} for a, b in zip(*data.values())
    ]
    rows = []
    outcomes = []
    for m in models:
        for i, c in enumerate(classes):
            if (m, i) in [("Assembly", 2), ("YOLO26m", 3)]:
                continue
            rows.append(dict(model=m, name=c, images=138, **binary(data[m], c)))
            for r in data[m]:
                code = ("T" if signal(r, c) == (r["gt"] == c) else "F") + (
                    "P" if signal(r, c) else "N"
                )
                outcomes.append(
                    {
                        "model": m,
                        "file": r["file"],
                        "gt": r["gt"],
                        "target": c,
                        "outcome": code,
                    }
                )
    table(ROOT / "roi.csv", rows)
    table(ROOT / "outcomes.csv", outcomes)
    for m, values in raw.items():
        for src in dict.fromkeys(r["source"] for r in values):
            subset = [r for r in values if r["source"] == src]
            print(
                m,
                src,
                len(subset),
                sum(bool(r["boxes"]) for r in subset),
                max(r["peak"] for r in subset),
                np.mean([r["ms"] for r in subset]),
                sum(signal(r, "shifted_component") for r in subset),
            )
    for m, items in data.items():
        print(
            m, "normal alarms", sum(bool(r["boxes"]) for r in items if r["gt"] == "ok")
        )
    tomb = next(
        r for r in rows if r["model"] == "Assembly" and r["name"] == "tombstone"
    )
    matrix = np.array([[tomb["tn"], tomb["fp"]], [tomb["fn"], tomb["tp"]]])
    plt.figure(figsize=(7, 5))
    plt.imshow(matrix, cmap="Blues")
    for (i, j), v in np.ndenumerate(matrix):
        plt.text(
            j, i, str(v), ha="center", color="white" if v > 35 else "black", fontsize=20
        )
    plt.xticks([0, 1], ["Нет сигнала", "Надгробие"])
    plt.yticks([0, 1], ["Другие", "Надгробие"])
    plt.ylabel("Разметка ROI")
    plt.xlabel("Решение по классу, шт.")
    finish("matrix", "Надгробие • Assembly • число фрагментов")
    labels = [
        names[classes.index(r["name"])] + " • " + r["model"]
        for r in rows
        if r["model"] != "Both"
    ]
    singles = [r for r in rows if r["model"] != "Both"]
    _fig, ax = plt.subplots(figsize=(9, 5))
    start = np.zeros(len(labels))
    for k, text, col in [("tp", "Найдено", "#16865b"), ("fn", "Пропущено", "#cb4d45")]:
        vals = [r[k] for r in singles]
        bars = ax.barh(labels, vals, left=start, label=text, color=col)
        ax.bar_label(
            bars, labels=[v or "" for v in vals], label_type="center", color="white"
        )
        start += vals
    ax.legend(loc="lower right")
    ax.set_xlabel("Положительные ROI, шт.")
    ax.set_xlim(0, 22)
    finish("hits", "Что обнаружили и пропустили")
    for key, metrics, title in [
        ("quality", ["precision", "recall", "f1"], "Качество по классам, %"),
        ("false", ["fp", "false_ok"], "Ложные сигналы по классу, шт."),
    ]:
        _fig, ax = plt.subplots(figsize=(11, 6))
        for j, k in enumerate(metrics):
            vals = [r[k] for r in rows]
            labels = [
                "N/A"
                if v == "N/A"
                else f"{100 * v:.1f}"
                if key == "quality"
                else str(v)
                for v in vals
            ]
            bars = ax.barh(
                np.arange(len(rows)) + 0.25 * j,
                [0 if v == "N/A" else v * 100 if key == "quality" else v for v in vals],
                0.24,
                label={"fp": "Все FP", "false_ok": "Из них на исправных"}.get(k, k),
                color=colors[j],
            )
            ax.bar_label(bars, labels=labels, fontsize=8, padding=2)
        ax.set_yticks(
            np.arange(len(rows)) + 0.2,
            [names[classes.index(r["name"])] + " • " + r["model"] for r in rows],
        )
        ax.legend(loc="lower right")
        ax.set_xlabel("Доля, %" if key == "quality" else "Фрагменты, шт.")
        finish(key, title)
    labels = [
        "ok",
        "missing_component",
        "shifted_component",
        "solder_bridge",
        "tombstone",
        "rotate",
        "tilt",
    ]
    ax = plt.subplots(figsize=(9, 4))[1]
    ax.bar_label(
        ax.bar(
            ["Норма", "Нет детали", "Сдвиг", "Мост", "Надгробие", "Поворот", "Наклон"],
            [sum(r["gt"] == k for r in data["Assembly"]) for k in labels],
            color=colors[0],
        )
    )
    ax.set_ylabel("Фрагменты, шт.")
    finish(
        "counts",
        "Состав тестовой части • общая для обеих моделей",
        "SMT v4 • 138 ROI • метки источника, без порога",
    )
    ax = plt.subplots(figsize=(10, 3.5))[1]
    a = np.array([[2, 0, 0, 2, 0, 2], [2, 1, 0, 0, 0, 2], [2, 1, 0, 2, 0, 2]])
    ax.imshow(a, cmap="YlGnBu", aspect="auto")
    for (i, j), v in np.ndenumerate(a):
        ax.text(
            j,
            i,
            ["Нет", "Опытный", "Выход"][v],
            color="white" if v == 2 else "black",
            ha="center",
        )
    ax.set_xticks(
        range(6),
        ["Отсутствие", "Надгробие", "Перекос", "Сдвиг", "Переворот", "Перемычка"],
    )
    ax.set_yticks(range(3), models)
    finish(
        "coverage",
        "Покрытие шести требований",
        "По словарям весов • наличие выхода не гарантирует качество",
    )
    examples = []
    for r in data["Assembly"]:
        c = "tombstone"
        tag = ("T" if signal(r, c) == (r["gt"] == c) else "F") + (
            "P" if signal(r, c) else "N"
        )
        if r["gt"] == c or r["gt"] == "ok" and sum(t == tag for _, t in examples) < 4:
            panel(r, c, tag, tag + str(len(examples)))
            examples.append((r, tag))
    _fig, axes = plt.subplots(3, 4, figsize=(11, 9))
    for ax, (r, tag) in zip(
        axes.flat,
        [
            pair
            for code in ["TP", "FN", "FP", "TN"]
            for pair in [p for p in examples if p[1] == code][:3]
        ],
    ):
        color = {"TP": "green", "FN": "red", "FP": "darkorange", "TN": "gray"}[tag]
        ax.imshow(read(r["file"])[:, :, ::-1])
        ax.set_title(r["file"].split("/")[-1] + " • " + tag, color=color, fontsize=9)
        ax.axis("off")
    finish(
        "sheet",
        "Надгробие • Assembly • совпадение меток, пропуски и ложные тревоги",
        "SMT v4 • 12 примеров из 138 • confidence ≥ 0,25 • GT в имени файла",
    )


if __name__ == "__main__":
    comparison()
