import time
from statistics import mean

import cv2 as cv
import numpy as np

from aoi import table
from board import Locator, render
from dataset_tools.augmentation import warp
from dataset_tools.inventory import OUT, WORK, dump, image, load
from engine import Assembly
from scripts.evaluate import match
from scripts.threshold_v3 import metrics


def changes(im):
    yield "original", 0, im, None
    h, w = im.shape[:2]
    for strength in [1, 2]:
        yield (
            "brightness",
            strength,
            np.clip(im.astype("int16") + 13 * strength, 0, 255).astype("uint8"),
            None,
        )
        yield (
            "contrast",
            strength,
            np.clip(
                (im.astype("float32") - 128) * (1 - 0.12 * strength) + 128, 0, 255
            ).astype("uint8"),
            None,
        )
        angle = 3 * strength
        rot = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        extent = np.abs(rot[:, :2]) @ [w, h]
        yield (
            "rotation",
            strength,
            None,
            cv.getRotationMatrix2D(
                (w / 2, h / 2), angle, min(np.array([w, h]) / extent)
            ),
        )
        yield "blur", strength, cv.GaussianBlur(im, (0, 0), 0.7 * strength), None
        rng = np.random.default_rng(42)
        yield (
            "noise",
            strength,
            np.clip(im + rng.normal(0, 3 * strength, im.shape), 0, 255).astype("uint8"),
            None,
        )
        yield (
            "jpeg",
            strength,
            cv.imdecode(
                cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, 90 - 20 * strength])[
                    1
                ],
                cv.IMREAD_COLOR,
            ),
            None,
        )
        small = cv.resize(
            im,
            None,
            fx=1 - 0.23 * strength,
            fy=1 - 0.23 * strength,
            interpolation=cv.INTER_AREA,
        )
        yield (
            "resolution",
            strength,
            cv.resize(small, (w, h), interpolation=cv.INTER_LINEAR),
            None,
        )


def locate(metric_records):
    grouped = {}
    for variant, records in metric_records.items():
        n, rank, hits = match(records, "component")
        eligible = sum(b["score"] >= 0.2 for _, b in rank)
        tp = int(hits[:eligible].sum())
        fp = eligible - tp
        fn = n - tp
        precision = tp / max(eligible, 1)
        recall = tp / max(n, 1)
        ap = []
        for iou in np.arange(0.5, 1, 0.05):
            _, _, matched = match(records, "component", float(iou))
            cum = np.cumsum(matched)
            ap.append(
                float(
                    np.mean(
                        [
                            np.max(
                                (cum / np.arange(1, len(cum) + 1))[cum / n >= level],
                                initial=0,
                            )
                            for level in np.linspace(0, 1, 101)
                        ]
                    )
                )
            )
        grouped[variant] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "ap50": ap[0],
            "ap5095": mean(ap),
            "confidence": mean([b["score"] for _, b in rank[:eligible]])
            if eligible
            else None,
        }
    return grouped


def robustness(limit):
    rows = [
        r
        for r in load(OUT / "manifest.json")
        if r["source_dataset"] == "namdayroi" and r["split"] == "test"
    ][:limit]
    if not rows:
        raise ValueError("No annotated board images")
    model = Locator()
    folder = WORK / "robustness_test"
    folder.mkdir(parents=True, exist_ok=True)
    records = {}
    manifest = []
    for index, r in enumerate(rows):
        im = image(r["processed_path"])
        for method, level, transformed, matrix in changes(im):
            gt = [{**a, "name": "component"} for a in r["objects"]]
            if matrix is not None:
                transformed, gt, _ = warp(im, gt, matrix)
            result = model.locate(transformed)
            variant = f"{method}_{level}"
            records.setdefault(variant, {})[r["image_id"]] = {
                "gt": gt,
                "pred": result["boxes"],
            }
            dest = folder / f"{r['image_id']}_{variant}.png"
            if level:
                cv.imencode(".png", transformed)[1].tofile(dest)
            manifest.append(
                {
                    "parent_image_id": r["image_id"],
                    "split": "robustness_test",
                    "variant": variant,
                    "processed_path": dest.as_posix() if level else r["processed_path"],
                    "matrix": matrix.tolist() if matrix is not None else None,
                    "gt": gt,
                    "ms": result["ms"],
                }
            )
            if index == 0 and (level in {0, 2}):
                cv.imencode(".jpg", render(transformed, result["boxes"]))[1].tofile(
                    OUT / f"inference_{variant}.jpg"
                )
    grouped = locate(records)
    original = grouped["original_0"]
    data = [
        {
            "variant": key,
            **value,
            "delta_fp": value["fp"] - original["fp"],
            "delta_fn": value["fn"] - original["fn"],
        }
        for key, value in grouped.items()
    ]
    table(OUT / "robustness.csv", data)
    dump(OUT / "robustness_predictions.json", records)
    dump(OUT / "robustness_manifest.json", manifest)
    compare_stability()
    print("Robustness", len(rows), len(data), original)


def evaluate():
    rows = [
        r
        for r in load(OUT / "manifest.json")
        if r["source_dataset"] == "smt_v4" and r["split"] == "test"
    ]
    scores = []
    classifier = Assembly()
    for r in rows:
        start = time.perf_counter()
        boxes, _ = classifier.detect(image(r["processed_path"]), 640, 0.05, 0.5)
        scores.append(
            {
                "image_id": r["image_id"],
                "label": r["original_class"],
                "score": max(
                    (b["score"] for b in boxes if b["name"] == "tombstone"), default=0
                ),
                "ms": 1000 * (time.perf_counter() - start),
            }
        )
    table(OUT / "roi_scores.csv", scores)
    result = metrics(scores, 0.46)
    dump(OUT / "roi_metrics.json", result)
    print(result)
    locator = Locator()
    for source in ["namdayroi", "wang", "nano"]:
        records = {}
        for r in load(OUT / "manifest.json"):
            if r["source_dataset"] != source:
                continue
            result = locator.locate(image(r["processed_path"]), confidence=0.001)
            records[r["image_id"]] = {
                "gt": [{**o, "name": "component"} for o in r["objects"]],
                "pred": result["boxes"],
            }
        if records:
            dump(OUT / (source + "_predictions.json"), records)
            dump(
                OUT / (source + "_metrics.json"),
                {"images": len(records), **locate({source: records})[source]},
            )


def compare_stability():
    """Track GT instances and match previously unmatched predictions by IoU."""
    from scripts.evaluate import overlap

    def identification(record):
        remaining = set(range(len(record["gt"])))
        false = []
        for pred in sorted(record["pred"], key=lambda p: -p["score"]):
            if pred["score"] < 0.2:
                break
            matches = [
                (overlap(pred["box"], record["gt"][i]["box"]), i)
                for i in sorted(remaining)
            ]
            iou, index = max(matches, default=(0, None))
            if iou >= 0.5:
                remaining.remove(index)
            else:
                false.append(pred["box"])
        return remaining, false

    def project(box, matrix):
        if matrix is None:
            return box
        x, y, u, v = box
        corners = cv.transform(
            np.asarray([[[x, y], [u, y], [u, v], [x, v]]]), np.asarray(matrix)
        )[0]
        return [*corners.min(axis=0), *corners.max(axis=0)]

    records = load(OUT / "robustness_predictions.json")
    params = {
        (r["parent_image_id"], r["variant"]): r["matrix"]
        for r in load(OUT / "robustness_manifest.json")
    }
    summary = []
    for variant, frames in records.items():
        new_fp = new_fn = recovered = fp_gone = 0
        for key, row in frames.items():
            previous, ongoing = identification(records["original_0"][key])
            misses, false = identification(row)
            new_fn += len(misses - previous)
            recovered += len(previous - misses)
            baseline = [project(box, params[key, variant]) for box in ongoing]
            for box in false:
                iou, index = max(
                    ((overlap(box, other), i) for i, other in enumerate(baseline)),
                    default=(0, None),
                )
                if iou >= 0.5:
                    baseline.pop(index)
                else:
                    new_fp += 1
            fp_gone += len(baseline)
        summary.append(
            {
                "variant": variant,
                "new_fp": new_fp,
                "fp_disappeared": fp_gone,
                "new_misses": new_fn,
                "recovered_objects": recovered,
            }
        )
    table(OUT / "stability.csv", summary)
