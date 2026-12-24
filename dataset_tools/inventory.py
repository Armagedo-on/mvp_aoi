import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

import cv2 as cv
import numpy as np

from dataset_tools.converters import read_labels, validate_objects
from dataset_tools.presets import INFO, MAPPING, items

OUT = Path("outputs/dataset_engineering")
WORK = Path("data_prepared")
TARGETS = (
    "missing_component",
    "tombstone",
    "skewed_component",
    "shifted_component",
    "flipped_component",
    "solder_bridge",
    "normal",
)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def image(path, flag=cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION):
    im = cv.imdecode(np.fromfile(path, dtype=np.uint8), flag)
    if im is None:
        raise ValueError("Cannot decode image")
    return im


def digest(data):
    return hashlib.sha256(data).hexdigest()


def map_object(obj, source):
    label = obj["original_class"]
    if source == "pcb_solder":
        unified = {"1": "excess_solder", "4": "insufficient_solder"}.get(
            label, "unmapped"
        )
    elif source in {"nano", "namdayroi", "wang"}:
        unified = "component"
    elif source == "spots" and label == "spot":
        unified = "solder_spot"
    else:
        unified = MAPPING.get(label, label if label in TARGETS else "unmapped")
    return {**obj, "unified_class": unified}


def inspect(spec, mapping=None):
    path, source, domain, split, kind, label, board_id = spec
    repo, version, license = INFO[source]
    payload = path.read_bytes()
    if not payload:
        raise ValueError("Empty file")
    im = image(path)
    h, w = im.shape[:2]
    original = path.parent.name if kind == "class" else None
    unified = MAPPING.get(original, "unmapped") if source == "smt_v4" else "unmapped"
    binary = None
    if source == "visa":
        original = path.stem
        binary = int(path.stem == "anomaly")
        unified = "anomaly" if binary else "normal"
    if kind == "mask":
        mask = image(label, cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
        if mask.shape != (h, w):
            raise ValueError("Mask dimensions do not match")
        if source != "resistor":
            binary = int(bool(mask.any()))
    objects = (
        [map_object(o, source) for o in read_labels(label, kind, w, h, path.name)]
        if kind in {"yolo", "voc", "csv", "coco"}
        else []
    )
    if mapping is not None:
        for obj in objects:
            obj["unified_class"] = mapping.get(obj["original_class"], "unmapped")
        if kind == "class":
            unified = mapping.get(original, "unmapped")
    validate_objects(objects, w, h)
    status = (
        "unlabeled"
        if kind == "none"
        else "ambiguous"
        if unified == "ambiguous"
        else "unmapped"
        if kind == "class" and unified == "unmapped"
        else "valid"
    )
    if kind in {"voc", "yolo", "csv", "coco"} and any(
        o["unified_class"] == "unmapped" for o in objects
    ):
        status = "unmapped"
    if objects:
        original = sorted({o["original_class"] for o in objects})
        unified = sorted({o["unified_class"] for o in objects})
    tiny = cv.resize(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY), (9, 8), interpolation=cv.INTER_AREA
    )
    dhash = np.packbits(tiny[:, 1:] > tiny[:, :-1]).tobytes().hex()
    return {
        "image_id": digest(path.as_posix().encode())[:24],
        "source_dataset": source,
        "source_url": "https://github.com/" + repo,
        "source_version": version,
        "source_image_id": path.relative_to("datasets").as_posix(),
        "original_path": path.as_posix(),
        "processed_path": path.as_posix(),
        "width": w,
        "height": h,
        "original_class": original,
        "unified_class": unified,
        "annotation_type": kind,
        "domain": domain,
        "board_id": board_id,
        "split": split,
        "is_augmented": False,
        "parent_image_id": None,
        "augmentation_parameters": None,
        "license": license,
        "checksum": digest(payload),
        "pixel_checksum": digest(str(im.shape).encode() + im.tobytes()),
        "dhash": dhash,
        "annotation_status": status,
        "annotation_path": label.as_posix() if label else None,
        "objects": objects,
        "binary_anomaly": binary,
        "bytes": len(payload),
    }


def audit(rows):
    exact = defaultdict(list)
    for r in rows:
        exact[r["pixel_checksum"]].append(r)
    issues = []
    holdouts = {"test", "val"}
    for group in exact.values():
        for a, b in itertools.combinations(group, 2):
            issues.append(
                {
                    "a": a["image_id"],
                    "b": b["image_id"],
                    "kind": "bytes" if a["checksum"] == b["checksum"] else "pixels",
                    "cross_split": a["split"] != b["split"],
                    "distance": 0,
                }
            )
        order = {"test": 0, "val": 1, "train": 2, "review": 3, "demo": 4}
        eligible = sorted(
            (r for r in group if r["split"] in holdouts | {"train"}),
            key=lambda r: (order[r["split"]], r["image_id"]),
        )
        for r in eligible[1:]:
            r["excluded_reason"] = "exact_duplicate"
    group_splits = defaultdict(set)
    for r in rows:
        if r["board_id"]:
            group_splits[r["board_id"]].add(r["split"])
    for r in rows:
        if (
            r["board_id"]
            and r["split"] == "train"
            and group_splits[r["board_id"]] & holdouts
        ):
            r["excluded_reason"] = "board_in_holdout"
    # Screen visually similar images. A close hash alone cannot establish identity.
    by_domain = defaultdict(list)
    for row in rows:
        by_domain[row["domain"]].append((int(row["dhash"], 16), row))
    for group in by_domain.values():
        for (x, a), (y, b) in itertools.combinations(group, 2):
            distance = (x ^ y).bit_count()
            if distance <= 4 and a["pixel_checksum"] != b["pixel_checksum"]:
                issues.append(
                    {
                        "a": a["image_id"],
                        "b": b["image_id"],
                        "kind": "near",
                        "cross_split": a["split"] != b["split"],
                        "distance": distance,
                    }
                )
    return issues


def run(limit=None, specs=()):
    from dataset_tools.imports import read_spec

    specs_items = list(items())
    mappings = {}
    for path in specs:
        extra, mapping = read_spec(path, set(INFO))
        specs_items.extend(extra)
        mappings[extra[0][1]] = mapping
    rows = []
    rejected = []
    for spec in itertools.islice(
        sorted(specs_items, key=lambda s: s[0].as_posix()), limit
    ):
        try:
            rows.append(inspect(spec, mappings.get(spec[1])))
        except (
            OSError,
            ValueError,
            KeyError,
            ElementTree.ParseError,
            cv.error,
        ) as error:
            rejected.append(
                {"path": spec[0].as_posix(), "reason": str(error), "source": spec[1]}
            )
    issues = audit(rows)
    dump(OUT / "inventory.json", rows)
    dump(OUT / "rejected.json", rejected)
    dump(OUT / "duplicates.json", issues)
    selected = [r for r in rows if "excluded_reason" not in r]
    dump(OUT / "manifest.json", selected)
    index = {r["source_image_id"]: r["image_id"] for r in selected}
    dump(
        OUT / "reference_pairs.json",
        [
            {"reference": index[a], "inspection": index[b], "board_id": group}
            for a, b, group in [
                ("nano/1.jpg", "nano/1.1.jpg", "nano-pair"),
                ("visa/normal.jpg", "visa/anomaly.jpg", "visa-pcb1-demo"),
                ("visa/normal.jpg", "visa/false-alarm.jpg", "visa-pcb1-demo"),
                ("golden.jpg", "inspect.jpg", "roland-pair"),
            ]
            if a in index and b in index
        ],
    )
    print(
        f"Decoded {len(rows)}, rejected {len(rejected)}, selected {len(selected)}, duplicate candidates {len(issues)}"
    )
