import copy
import hashlib
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

from dataset_tools.converters import bounds, validate_objects
from dataset_tools.inventory import OUT, WORK, dump, image, load

CONFIG = Path(__file__).with_name("AUGMENTATION_CONFIG.yaml")
PROFILES = ("geometry", "lighting", "camera", "combined")
EPS = 1e-5


def warp(im, objects, matrix, minimum=4, mask=None):
    h, w = im.shape[:2]
    items = copy.deepcopy(objects)

    def transform(points):
        q = cv.transform(np.asarray([points], dtype=np.float64), matrix)[0]
        if (q < -EPS).any() or (q > np.array([w, h]) + EPS).any():
            raise ValueError("Object crosses frame")
        return q.clip([0, 0], [w, h]).tolist()

    for obj in items:
        x, y, u, v = obj["box"]
        box = transform([[x, y], [u, y], [u, v], [x, v]])
        if "polygon" in obj:
            obj["polygon"] = transform(obj["polygon"])
            box = obj["polygon"]
        if "polygons" in obj:
            obj["polygons"] = [transform(p) for p in obj["polygons"]]
            box = [p for poly in obj["polygons"] for p in poly]
        obj["box"] = bounds(box)
        a, b, c, d = obj["box"]
        if min(c - a, d - b) < minimum:
            raise ValueError("Object became too small")
    validate_objects(items, w, h)
    # Convert edge coordinates to OpenCV pixel-centre coordinates.
    affine = matrix.copy()
    affine[:, 2] += matrix[:, :2] @ [0.5, 0.5] - 0.5
    output = cv.warpAffine(
        im, affine, (w, h), borderMode=cv.BORDER_CONSTANT, borderValue=(112, 112, 112)
    )
    if mask is not None:
        transformed = cv.warpAffine(mask, affine, (w, h), flags=cv.INTER_NEAREST)
        if mask.any() and (
            not transformed.any()
            or np.count_nonzero(transformed) < 0.55 * np.count_nonzero(mask)
        ):
            raise ValueError("Mask visibility loss")
        mask = transformed
    return output, items, mask


def transform(im, objects, mask, rng, config, profile):
    h, w = im.shape[:2]
    parameters = {}
    if profile in {"geometry", "combined"}:
        g = config["geometry"]
        angle = rng.uniform(-g["rotate"], g["rotate"])
        margin = g["translate"]
        shift = rng.uniform(-margin, margin, 2) * [w, h]
        # Fit the entire retained classification ROI inside the output frame.
        matrix = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        extent = np.abs(matrix[:, :2]) @ [w, h]
        scale = min(
            1 + rng.uniform(-g["scale"], g["scale"]),
            *(([w, h] - 2 * np.abs(shift)) / extent),
        )
        matrix = cv.getRotationMatrix2D((w / 2, h / 2), angle, float(scale))
        matrix[:, 2] += shift
        im, objects, mask = warp(im, objects, matrix, g["min_box_px"], mask)
        parameters["geometry"] = {
            "angle": angle,
            "scale": scale,
            "shift": shift.tolist(),
            "matrix": matrix.tolist(),
        }
    if profile in {"lighting", "combined"}:
        g = config["lighting"]
        p = {k: float(rng.uniform(-v, v)) for k, v in g.items()}
        y = im.astype("float32")
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)[:, :, None]
        y = gray + (y - gray) * (1 + p["saturation"])
        y = ((y - 127.5) * (1 + p["contrast"]) + 127.5 + p["brightness"]).clip(0, 255)
        y = 255 * (y / 255) ** (1 + p["gamma"])
        y = y * np.linspace(1 - p["gradient"], 1 + p["gradient"], w)[None, :, None]
        y += np.array([-p["temperature"], 0, p["temperature"]])
        im = y.clip(0, 255).astype("uint8")
        parameters["lighting"] = p
    if profile in {"camera", "combined"}:
        g = config["camera"]
        blur = g["blur"]
        if blur:
            im = cv.GaussianBlur(im, (3, 3), blur)
        if g["noise"]:
            im = (im + rng.normal(0, g["noise"], im.shape)).clip(0, 255).astype("uint8")
        if g["jpeg_quality"] < 100:
            im = cv.imdecode(
                cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, g["jpeg_quality"]])[
                    1
                ],
                cv.IMREAD_COLOR,
            )
        parameters["camera"] = g
    return im, objects, mask, parameters


def generate(profile="combined", count=1, minority=False, limit=None):
    if count not in range(1, 6):
        raise ValueError("Use 1–5 derivatives")
    config = yaml.safe_load(CONFIG.read_text())
    tag = f"{profile}_{count}" + ("_minority" if minority else "")
    target = WORK / "augmented" / tag
    target.mkdir(parents=True, exist_ok=True)
    originals = [
        r
        for r in load(OUT / "manifest.json")
        if r["split"] == "train" and r["annotation_status"] == "valid"
    ]
    if minority:
        originals = [
            r
            for r in originals
            if (
                {r["unified_class"]}
                if isinstance(r["unified_class"], str)
                else set(r["unified_class"])
            )
            & set(config["minority"])
        ]
    previous = OUT / (tag + ".json")
    cached = {r["image_id"]: r for r in load(previous)} if previous.exists() else {}
    results = []
    rejects = []
    started = time.perf_counter()
    used = sum(p.stat().st_size for p in (WORK / "augmented").rglob("*") if p.is_file())
    for r in originals[:limit]:
        im = image(r["processed_path"])
        for i in range(count):
            key = hashlib.sha256(
                f"{profile}:{i}:{r['image_id']}:{r['checksum']}:{config}".encode()
            ).hexdigest()[:24]
            path = target / (key + ".jpg")
            mask_path = target / (key + "_mask.png")
            seed = int(key[:16], 16)
            existing = cached.get(key)
            if (
                existing
                and path.is_file()
                and hashlib.sha256(path.read_bytes()).hexdigest()
                == existing["checksum"]
                and (r["annotation_type"] != "mask" or mask_path.is_file())
            ):
                results.append(existing)
                continue
            try:
                mask = (
                    image(r["annotation_path"], cv.IMREAD_GRAYSCALE)
                    if r["annotation_type"] == "mask"
                    else None
                )
                transformed, objects, mask, params = transform(
                    im, r["objects"], mask, np.random.default_rng(seed), config, profile
                )
                data = cv.imencode(".jpg", transformed, [cv.IMWRITE_JPEG_QUALITY, 96])[
                    1
                ].tobytes()
                mask_data = (
                    cv.imencode(".png", mask)[1].tobytes() if mask is not None else None
                )
                delta = len(data) - (path.stat().st_size if path.exists() else 0)
                if mask_data is not None:
                    delta += len(mask_data) - (
                        mask_path.stat().st_size if mask_path.exists() else 0
                    )
                if used + delta > config["max_disk_mib"] * 2**20:
                    raise ValueError("Disk budget exceeded")
                if not path.exists() or path.read_bytes() != data:
                    tmp = path.with_suffix(".tmp")
                    tmp.write_bytes(data)
                    tmp.replace(path)
                if mask_data is not None:
                    mask_path.write_bytes(mask_data)
                used += delta
                results.append(
                    {
                        **r,
                        "image_id": key,
                        "processed_path": path.as_posix(),
                        "is_augmented": True,
                        "parent_image_id": r["image_id"],
                        "augmentation_parameters": {
                            "profile": profile,
                            "seed": seed,
                            **params,
                        },
                        "checksum": hashlib.sha256(data).hexdigest(),
                        "bytes": len(data),
                        "objects": objects,
                        "annotation_path": mask_path.as_posix()
                        if mask_data is not None
                        else None,
                        "pixel_checksum": None,
                        "dhash": None,
                    }
                )
            except (ValueError, cv.error) as error:
                rejects.append(
                    {"image_id": r["image_id"], "variant": i, "reason": str(error)}
                )
    dump(OUT / (tag + ".json"), results)
    dump(
        OUT / (tag + "_summary.json"),
        {
            "images": len(results),
            "unique_originals": len({r["parent_image_id"] for r in results}),
            "objects": sum(len(r["objects"]) for r in results),
            "bytes": sum(r["bytes"] for r in results),
            "seconds": time.perf_counter() - started,
            "rejected": rejects,
        },
    )
    print(tag, len(results), len(rejects))
