"""Cross-check evaluator and preprocessing using the existing real inputs."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import box_convert, box_iou
from ultralytics.utils.ops import scale_boxes

from aoi import Detector, read
from engine import ROOT
from scripts.evaluate import FILES, MAP, overlap, truth


def run():
    model = Detector()
    im = read("datasets/mostly-ok.png")
    model.detect(im)
    tensor = model.model.predictor.preprocess([im]).cpu().numpy()
    ref = model.model.predictor.pre_transform([im])[0]
    np.testing.assert_allclose(
        tensor[0].transpose(1, 2, 0), ref[:, :, ::-1] / 255.0, atol=1e-6
    )
    info = {
        "tensor": list(tensor.shape),
        "range": [float(tensor.min()), float(tensor.max())],
        "rgb": True,
        "end2end": bool(model.model.model.end2end),
    }
    records = json.loads(Path("outputs/metrics/records.json").read_text())
    orientation = Counter()
    fractions = []
    errors = []
    sizes = []
    ious = []
    for f in FILES:
        path = Path("datasets/images") / f
        with Image.open(path) as image:
            orientation[str(image.getexif().get(274))] += 1
        im = read(path)
        h, w = im.shape[:2]
        sizes.append([w, h])
        gt = truth(f, im)
        assert gt == records[f]["gt"] and len(gt) == 1
        cls, *points = np.loadtxt(Path("datasets/labels") / (path.stem + ".txt"))
        coords = np.array(points).reshape(-1, 2)
        assert np.all((0 <= coords) & (coords <= 1)) and MAP[int(cls)] == gt[0]["name"]
        xywh = np.r_[
            coords.mean(0) * 0 + (coords.max(0) + coords.min(0)) / 2,
            np.ptp(coords, axis=0),
        ] * [w, h, w, h]
        box = box_convert(torch.tensor(xywh[None]), "cxcywh", "xyxy")
        np.testing.assert_allclose(box[0], gt[0]["box"], atol=1e-6)
        fractions.append(xywh[2] * xywh[3] / w / h)
        scale = 640 / max(w, h)
        transformed = box * scale + torch.tensor(
            [round((640 - w * scale) / 2 - 0.1), round((640 - h * scale) / 2 - 0.1)] * 2
        )
        restored = scale_boxes((640, 640), transformed, (h, w))
        errors.append(float((restored - box).abs().max()))
        for b in records[f]["pred"]:
            v = overlap(b["box"], gt[0]["box"])
            np.testing.assert_allclose(
                v,
                box_iou(torch.tensor([b["box"]], dtype=torch.float64), box).item(),
                atol=1e-6,
            )
            if b["name"] == gt[0]["name"]:
                ious.append(v)
    info.update(
        exif=orientation,
        min_wh=np.min(sizes, axis=0).tolist(),
        max_wh=np.max(sizes, axis=0).tolist(),
        mean_box_area=float(np.mean(fractions)),
        max_roundtrip_error=max(errors),
        same_class_iou=ious,
        candidates=Counter(b["name"] for r in records.values() for b in r["pred"]),
    )
    (ROOT / "audit.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    run()
