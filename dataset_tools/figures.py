import csv
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np

from dataset_tools.augmentation import warp
from dataset_tools.inventory import OUT, TARGETS, dump, image, load


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / (name + ".png"), dpi=165, bbox_inches="tight")
    plt.close(fig)


def counts(ax, title, data):
    ax.barh(list(data), list(data.values()), color="#287b83")
    ax.invert_yaxis()
    ax.set_title(title, fontsize=11)
    ax.spines[["right", "top"]].set_visible(False)
    ax.bar_label(ax.containers[0], padding=3, fontsize=8)
    ax.margins(x=0.18)


def classes(rows):
    return Counter(
        r["unified_class"]
        for r in rows
        if isinstance(r["unified_class"], str) and r["unified_class"] in TARGETS
    )


def statistics():
    rows = load(OUT / "inventory.json")
    selected = load(OUT / "manifest.json")
    aug = load(OUT / "combined_3.json") if (OUT / "combined_3.json").exists() else []
    train = [r for r in selected if r["split"] == "train"]
    known = [r for r in train if r["annotation_status"] == "valid"]
    labels = [
        "Отсутствие",
        "Надгробие",
        "Перекос",
        "Смещение",
        "Переворот",
        "Перемычка",
        "Исправно",
    ]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    counts(
        ax[0, 0],
        "Декодированные изображения по источникам",
        Counter(r["source_dataset"] for r in rows),
    )
    counts(
        ax[0, 1], "Снимки по визуальным доменам", Counter(r["domain"] for r in selected)
    )
    counts(ax[1, 0], "Манифест по выборкам", Counter(r["split"] for r in selected))
    pending = sum(
        r["split"] in {"demo", "review"}
        or r["annotation_status"] in {"unmapped", "ambiguous", "unlabeled"}
        for r in selected
    )
    counts(
        ax[1, 1],
        "Статус для основного анализа",
        {
            "Пригодная разметка": len(selected) - pending,
            "Резерв и демо": pending,
            "Брак и точные дубли": len(rows)
            - len(selected)
            + len(load(OUT / "rejected.json")),
        },
    )
    finish(fig, "inventory_plots")
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    a = classes(known)
    b = classes(known + aug)
    counts(
        ax[0], "Классы train до расширения", dict(zip(labels, [a[k] for k in TARGETS]))
    )
    counts(
        ax[1],
        "Классы train после combined ×3",
        dict(zip(labels, [b[k] for k in TARGETS])),
    )
    counts(
        ax[2],
        "Исходные и производные",
        {"Пригодные train": len(known), "Производные ×3": len(aug), "Новые дефекты": 0},
    )
    finish(fig, "balance_plots")
    objects = [o for r in selected for o in r["objects"]]
    geometry = [
        {
            "width": o["box"][2] - o["box"][0],
            "height": o["box"][3] - o["box"][1],
            "relative_area": (o["box"][2] - o["box"][0])
            * (o["box"][3] - o["box"][1])
            / (r["width"] * r["height"]),
            "domain": r["domain"],
        }
        for r in selected
        for o in r["objects"]
    ]
    fig, ax = plt.subplots(2, 2, figsize=(9, 6))
    for k, data, title in [
        (
            ax[0, 0],
            [r["width"] * r["height"] / 1e6 for r in selected],
            "Разрешение, Мп",
        ),
        (
            ax[0, 1],
            [r["width"] / r["height"] for r in selected],
            "Отношение ширины к высоте",
        ),
        (
            ax[1, 0],
            [np.sqrt(o["width"] * o["height"]) for o in geometry],
            "Корень площади рамки, px",
        ),
        (
            ax[1, 1],
            [100 * o["relative_area"] for o in geometry],
            "Доля кадра в рамке, %",
        ),
    ]:
        k.hist(data, bins=24, color="#287b83")
        k.set_title(title)
    finish(fig, "dimensions_plots")
    dump(
        OUT / "statistics.json",
        {
            "images": len(rows),
            "selected": len(selected),
            "objects": len(objects),
            "by_source": Counter(r["source_dataset"] for r in rows),
            "by_domain": Counter(r["domain"] for r in selected),
            "by_split": Counter(r["split"] for r in selected),
            "train_before": a,
            "train_after": b,
            "all_targets": classes(selected),
            "width_range": [
                min(r["width"] for r in rows),
                max(r["width"] for r in rows),
            ],
            "height_range": [
                min(r["height"] for r in rows),
                max(r["height"] for r in rows),
            ],
            "object_dimensions": geometry,
            "objects_per_image": {
                r["image_id"]: len(r["objects"])
                for r in selected
                if r["annotation_type"] in {"voc", "yolo", "coco", "csv"}
            },
            "object_classes": Counter(o["unified_class"] for o in objects),
        },
    )
    if (OUT / "robustness.csv").exists():
        data = list(csv.DictReader((OUT / "robustness.csv").open()))
        fig, ax = plt.subplots(figsize=(11, 5))
        x = np.arange(len(data))
        for k in ["precision", "recall", "f1"]:
            ax.plot(x, [float(r[k]) for r in data], marker="o", label=k)
        ax.set_xticks(x, [r["variant"] for r in data], rotation=45, ha="right")
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.set_title("Локализация компонентов на одних и тех же платах")
        finish(fig, "robustness_plot")


def sample(ax, row, title, boxes=True):
    im = image(row["processed_path"])
    for o in row["objects"] if boxes else []:
        if "polygon" in o:
            cv.polylines(
                im,
                [np.asarray(o["polygon"], dtype=np.int32)],
                True,
                (250, 220, 30),
                max(1, im.shape[1] // 600),
            )
        x, y, u, v = map(round, o["box"])
        cv.rectangle(im, (x, y), (u, v), (40, 245, 65), max(1, im.shape[1] // 900))
    shrink = min(1, 900 / max(im.shape[:2]))
    if shrink < 1:
        im = cv.resize(im, None, fx=shrink, fy=shrink, interpolation=cv.INTER_AREA)
    ax.imshow(im[:, :, ::-1])
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def galleries():
    rows = load(OUT / "manifest.json")
    sets = sorted({r["source_dataset"] for r in rows})
    fig, ax = plt.subplots(3, 4, figsize=(12, 8))
    for a in ax.flat:
        a.axis("off")
    for a, source in zip(ax.flat, sets):
        r = next(r for r in rows if r["source_dataset"] == source)
        sample(a, r, f"{source} • {r['annotation_type']}")
        if r["annotation_type"] == "mask":
            mask = image(r["annotation_path"], cv.IMREAD_GRAYSCALE)
            a.imshow(
                np.ma.masked_where(mask == 0, mask),
                alpha=0.42,
                cmap="autumn",
                extent=a.images[0].get_extent(),
            )
    finish(fig, "sources_gallery")
    fig, ax = plt.subplots(2, 3, figsize=(10, 6))
    for a in ax.flat:
        a.axis("off")
    for a, label in zip(
        ax.flat,
        [k for k in TARGETS if k not in {"skewed_component", "flipped_component"}],
    ):
        row = next(
            r
            for r in rows
            if r["source_dataset"] == "smt_v4" and r["unified_class"] == label
        )
        sample(a, row, "SMT v4 • " + label)
    finish(fig, "classes_gallery")
    all_aug = [
        (key, load(OUT / (key + "_1.json")))
        for key in ["geometry", "lighting", "camera", "combined"]
    ]
    original = next(
        r for r in rows if r["image_id"] == all_aug[0][1][0]["parent_image_id"]
    )
    fig, ax = plt.subplots(1, 5, figsize=(13, 4))
    sample(ax[0], original, "SMT v4 • " + original["original_class"])
    for a, (key, group) in zip(ax[1:], all_aug):
        sample(
            a,
            next(r for r in group if r["parent_image_id"] == original["image_id"]),
            key,
        )
    finish(fig, "augmentation_gallery")
    board = next(r for r in rows if r["source_dataset"] == "namdayroi")
    im = image(board["processed_path"])
    h, w = im.shape[:2]
    matrix = cv.getRotationMatrix2D((w / 2, h / 2), 8, 0.88)
    after, objects, _ = warp(im, board["objects"], matrix)
    qa = OUT / "box_transform.jpg"
    cv.imencode(".jpg", after)[1].tofile(qa)
    fig, ax = plt.subplots(1, 3, figsize=(12, 5))
    sample(ax[0], board, "namdayroi • YOLO → xyxy")
    sample(
        ax[1],
        {**board, "processed_path": qa.as_posix(), "objects": objects},
        "8° • рамки преобразованы",
    )
    bad = np.asarray([[1.0, 0.0, 0.42 * w], [0.0, 1.0, 0.0]])
    try:
        warp(im, board["objects"], bad)
    except ValueError:
        reject = OUT / "rejected_geometry.jpg"
        cv.imencode(".jpg", cv.warpAffine(im, bad, (w, h)))[1].tofile(reject)
        sample(
            ax[2],
            {**board, "processed_path": reject.as_posix()},
            "Отклонено • рамка вне кадра",
            boxes=False,
        )
    finish(fig, "boxes_gallery")
    files = [
        ("original_0", "Оригинал"),
        ("rotation_2", "Поворот 6°"),
        ("noise_2", "Шум σ6"),
        ("jpeg_2", "JPEG 50"),
    ]
    if all((OUT / f"inference_{key}.jpg").exists() for key, _ in files):
        fig, ax = plt.subplots(2, 2, figsize=(10, 8))
        for a, (key, title) in zip(ax.flat, files):
            sample(
                a,
                {"processed_path": (OUT / f"inference_{key}.jpg").as_posix()},
                f"namdayroi • any • {title}",
                boxes=False,
            )
        finish(fig, "model_gallery")
