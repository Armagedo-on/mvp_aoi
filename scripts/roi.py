import json
import sys
import time
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np

from aoi import Detector, read
from engine import CANON, ROOT, Assembly
from scripts.download_v2 import SOURCES, files
from scripts.study import peak


def manifests():
    ROOT.mkdir(exist_ok=True, parents=True)
    seen = {}
    hashes = []
    groups = {}
    for f in files:
        p = Path("datasets") / f
        im = read(p)
        h, w = im.shape[:2]
        key = f.split("/")[0]
        url = SOURCES[key]
        split = "external"
        gt = []
        mask = None
        label = "shifted_component"
        kind = "ROI"
        category = "B"
        if key == "dataset_v4":
            _, split, label, _ = f.split("/")
        elif key == "image":
            label = "resistor"
            mask = str(p.parent.parent / "GT" / p.name)
            kind = "mask"
        elif key == "416x416":
            category = "C"
            kind = "VOC"
            label = "spot"
            for obj in ET.parse(
                str(p).replace("JPEGImages", "Annotations").replace(".jpg", ".xml")
            ).findall("object"):
                gt.append(
                    {
                        "name": obj.findtext("name"),
                        "box": [
                            float(obj.findtext("bndbox/" + k))
                            for k in ["xmin", "ymin", "xmax", "ymax"]
                        ],
                    }
                )
        digest = sha256(im.tobytes()).hexdigest()
        small = cv.resize(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (9, 8))
        dh = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")
        near = next((path for val, path in hashes if (dh ^ val).bit_count() <= 4), None)
        hashes.append((dh, f))
        row = {
            "dataset_id": key,
            "version": url.split("/")[2],
            "source_url": "https://github.com/"
            + url.replace("/" + url.split("/")[2] + "/", ""),
            "license": "MIT" if key == "dataset_v4" else "unknown",
            "category": category,
            "image_path": p.as_posix(),
            "image_width": w,
            "image_height": h,
            "board_id": None,
            "original_class": label,
            "normalized_class": CANON.get(label, label),
            "annotation_type": kind,
            "bounding_box": gt,
            "mask_path": mask,
            "image_label": label,
            "viewpoint": "unknown",
            "split": split,
            "annotation_source": f,
            "sha256": digest,
            "duplicate": seen.get(digest),
            "near": near,
        }
        groups.setdefault(key, []).append(row)
        seen[digest] = f
    for k, rows in groups.items():
        (ROOT / (k + ".json")).write_text(json.dumps(rows, indent=2))
    print({k: len(v) for k, v in groups.items()})


def run(key):
    m = Assembly() if key == "Assembly" else Detector()
    m.detect(read("datasets/mostly-ok.png"))
    with (ROOT / (key + ".jsonl")).open("w") as stream:
        for source in ["dataset_v4", "shifted_component", "416x416", "image"]:
            if source != "dataset_v4" and key == "Assembly":
                continue
            for r in json.loads((ROOT / (source + ".json")).read_text()):
                if r["duplicate"] or r["split"] == "val":
                    continue
                im = read(r["image_path"])
                t = time.perf_counter()
                boxes, _ = m.detect(im, 640, 0.25, 0.5)
                ms = (time.perf_counter() - t) * 1000
                stream.write(
                    json.dumps(
                        {
                            "file": r["image_path"],
                            "source": source,
                            "gt": r["normalized_class"],
                            "boxes": boxes,
                            "ms": ms,
                            "peak": peak(),
                        }
                    )
                    + "\n"
                )
                stream.flush()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        manifests()
    else:
        run(sys.argv[1])
