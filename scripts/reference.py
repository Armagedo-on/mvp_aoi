import argparse
import json
import re
from pathlib import Path

import cv2 as cv
import numpy as np

from aoi import OUT, draw, png, read


def register(ref, im):
    def gray(a):
        return cv.cvtColor(a, cv.COLOR_BGR2GRAY)

    orb = cv.ORB_create(5000)
    a, d = orb.detectAndCompute(gray(im), None)
    b, e = orb.detectAndCompute(gray(ref), None)
    result = {"status": "REVIEW REQUIRED", "boxes": [], "reason": "alignment"}
    if d is None or e is None or len(e) < 2:
        return None, result
    pairs = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(d, e, k=2)
    good = [m for m, n in pairs if m.distance < 0.72 * n.distance]
    if len(good) < 16:
        return None, result
    src = np.float32([a[m.queryIdx].pt for m in good])
    dst = np.float32([b[m.trainIdx].pt for m in good])
    H, mask = cv.findHomography(src, dst, cv.RANSAC, 3)
    if H is None:
        return None, result
    h, w = ref.shape[:2]
    inside = mask.ravel() > 0
    result.update(inliers=int(inside.sum()), ratio=float(mask.mean()))
    if (
        inside.sum() < 14
        or mask.mean() < 0.45
        or cv.contourArea(cv.convexHull(dst[inside])) < 0.12 * h * w
    ):
        return None, result
    valid = cv.warpPerspective(np.full(im.shape[:2], 255, np.uint8), H, (w, h))
    if cv.countNonZero(valid) < 0.85 * w * h:
        return None, result
    errors = np.linalg.norm(
        cv.perspectiveTransform(src[inside, None, :], H)[:, 0] - dst[inside], axis=1
    )
    result["median_error_px"] = float(np.median(errors))
    result["coverage"] = float(cv.countNonZero(valid) / (w * h))
    if result["median_error_px"] > 2.0:
        return None, result
    result["homography"] = H.tolist()
    return cv.warpPerspective(im, H, (w, h)), result


def compare(ref, im):
    def gray(a):
        return cv.cvtColor(a, cv.COLOR_BGR2GRAY)

    aligned, result = register(ref, im)
    if aligned is None:
        return None, result
    h, w = ref.shape[:2]
    valid = cv.warpPerspective(
        np.full(im.shape[:2], 255, np.uint8), np.array(result["homography"]), (w, h)
    )

    def blur(a):
        return cv.GaussianBlur(gray(a), (7, 7), 0)

    diff = cv.absdiff(blur(ref), blur(aligned))
    changes = cv.bitwise_and(
        cv.threshold(diff, 50, 255, cv.THRESH_BINARY)[1],
        cv.erode(valid, np.ones((11, 11), np.uint8)),
    )
    changes = cv.morphologyEx(changes, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    for contour in cv.findContours(changes, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[
        0
    ]:
        if cv.contourArea(contour) < max(45, h * w * 0.00005):
            continue
        x, y, u, v = cv.boundingRect(contour)
        result["boxes"].append({"name": "visual_anomaly", "box": [x, y, x + u, y + v]})
    result["reason"] = (
        "visual differences" if result["boxes"] else "no significant differences"
    )
    if not result["boxes"]:
        result["status"] = "NO DEFECTS DETECTED"
    return np.hstack([ref, draw(aligned, result["boxes"])]), result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("profile")
    p.add_argument("image", type=Path)
    p.add_argument("--golden", type=Path)
    a = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", a.profile):
        p.error("Invalid profile")
    ref = Path("profiles") / (a.profile + ".png")
    if a.golden:
        if ref.exists():
            p.error("Profile exists")
        png(ref, read(a.golden))
    image, r = compare(read(ref), read(a.image))
    folder = OUT / "reference" / a.profile
    folder.mkdir(parents=True, exist_ok=True)
    (folder / (a.image.stem + ".json")).write_text(json.dumps(r, indent=2))
    if image is not None:
        png(folder / (a.image.stem + ".png"), image)
    print(r["status"], r["reason"], len(r["boxes"]))
