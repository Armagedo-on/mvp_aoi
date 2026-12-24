"""Export each domain/source separately, preserving task and official splits."""

import shutil
from pathlib import Path

import yaml

from dataset_tools.inventory import OUT, WORK, dump, load


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.read_bytes() != Path(src).read_bytes():
        shutil.copyfile(src, dst)


def export(format="yolo", augmented=None):
    rows = load(OUT / "manifest.json")
    if augmented:
        rows += load(OUT / (augmented + ".json"))
    grouped = {}
    rendered = []
    for r in rows:
        kind = r["annotation_type"]
        if r["annotation_status"] != "valid" or r["split"] not in {
            "train",
            "val",
            "test",
            "review",
        }:
            continue
        category = (
            "detection"
            if kind in {"voc", "yolo", "csv", "coco"}
            else "classification"
            if kind == "class" and r["domain"] != "reference_pairs"
            else "anomaly"
        )
        base = (
            WORK
            / "unified"
            / (augmented or "original")
            / category
            / r["source_dataset"]
        )
        name = r["image_id"] + Path(r["processed_path"]).suffix
        split = r["split"]
        if category == "classification":
            dest = base / split / r["unified_class"] / name
        else:
            dest = base / "images" / split / name
        copy(r["processed_path"], dest)
        rendered.append({**r, "processed_path": dest.as_posix()})
        if category == "detection" and split != "review":
            grouped.setdefault(base, []).append((r, name))
        if category == "anomaly" and kind == "mask":
            copy(
                r["annotation_path"],
                base
                / "masks"
                / split
                / (r["image_id"] + Path(r["annotation_path"]).suffix),
            )
    for base, members in grouped.items():
        labels = sorted({o["unified_class"] for r, _ in members for o in r["objects"]})
        ids = {label: i for i, label in enumerate(labels)}
        if format == "yolo":
            conf = {"names": labels}
            for r, name in members:
                lines = []
                w, h = r["width"], r["height"]
                for o in r["objects"]:
                    x, y, u, v = o["box"]
                    values = [
                        (x + u) / (2 * w),
                        (y + v) / (2 * h),
                        (u - x) / w,
                        (v - y) / h,
                    ]
                    lines.append(
                        str(ids[o["unified_class"]])
                        + " "
                        + " ".join(f"{n:.9f}" for n in values)
                    )
                dest = base / "labels" / r["split"] / (Path(name).stem + ".txt")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text("\n".join(lines), encoding="ascii")
                conf[r["split"]] = "images/" + r["split"]
            (base / "dataset.yaml").write_text(yaml.safe_dump(conf), encoding="utf8")
        else:
            images = []
            annotations = []
            for number, (r, name) in enumerate(members, 1):
                images.append(
                    {
                        "id": number,
                        "file_name": r["split"] + "/" + name,
                        "width": r["width"],
                        "height": r["height"],
                    }
                )
                for o in r["objects"]:
                    x, y, u, v = o["box"]
                    polygons = (
                        [o["polygon"]] if "polygon" in o else o.get("polygons", [])
                    )
                    area = (u - x) * (v - y)
                    if polygons:
                        area = sum(
                            abs(
                                sum(
                                    x1 * y2 - x2 * y1
                                    for (x1, y1), (x2, y2) in zip(
                                        poly, poly[1:] + poly[:1]
                                    )
                                )
                            )
                            / 2
                            for poly in polygons
                        )
                    annotations.append(
                        {
                            "id": len(annotations) + 1,
                            "image_id": number,
                            "category_id": ids[o["unified_class"]] + 1,
                            "bbox": [x, y, u - x, v - y],
                            "area": area,
                            "iscrowd": 0,
                            "segmentation": [
                                [n for point in p for n in point] for p in polygons
                            ],
                        }
                    )
            dump(
                base / "annotations.json",
                {
                    "images": images,
                    "annotations": annotations,
                    "categories": [
                        {"id": i + 1, "name": label} for i, label in enumerate(labels)
                    ],
                },
            )
    lookup = {r["image_id"]: r for r in rows}
    pairs = load(OUT / "reference_pairs.json")
    for pair in pairs:
        for role in ["reference", "inspection"]:
            r = lookup[pair[role]]
            base = (
                WORK
                / "unified"
                / (augmented or "original")
                / "reference_pairs"
                / r["source_dataset"]
            )
            p = Path(r["original_path"])
            copy(p, base / p.name)
            pair[role + "_path"] = (base / p.name).as_posix()
            if r["annotation_path"]:
                ann = Path(r["annotation_path"])
                copy(ann, base / ann.name)
    dump(WORK / "unified" / (augmented or "original") / "pairs.json", pairs)
    dump(WORK / "unified" / (augmented or "original") / "manifest.json", rendered)
    print("Exported", len(rendered), "and", len(pairs), "pairs")
