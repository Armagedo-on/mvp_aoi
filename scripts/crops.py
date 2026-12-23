import json
from pathlib import Path
from urllib.parse import quote

from aoi import OUT, Detector, draw, png, read, table
from scripts.download_assets import ThreadPoolExecutor, fetch
from scripts.evaluate import MET, stats


def get(f):
    local = "datasets/" + f.replace("short/short (", "short/").replace(").png", ".png")
    fetch(
        "furkanulger/solder-joint-dataset/2fddbaf6105f442faf760ba78a8f951d2e22ca97/"
        + quote(f),
        local,
    )
    return local


if __name__ == "__main__":
    files = [f"short/short ({i}).png" for i in range(1, 51)] + Path(__file__).with_name(
        "normal.txt"
    ).read_text().splitlines()
    with ThreadPoolExecutor(5) as pool:
        paths = list(pool.map(get, files))
    model = Detector()
    rows = []
    seen = set()
    for file, path in zip(files, paths):
        im = read(path)
        if im.tobytes() in seen:
            continue
        seen.add(im.tobytes())
        boxes, _ = model.detect(im)
        score = max(
            (b["score"] for b in boxes if b["name"] == "solder_bridge"), default=0
        )
        code = ("T" if file.startswith("short") == bool(score) else "F") + (
            "P" if score else "N"
        )
        if not any(r["code"] == code for r in rows):
            import cv2

            png(
                OUT / "crops" / (code + ".png"),
                draw(
                    cv2.resize(im, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST),
                    [
                        b | {"box": [v * 8 for v in b["box"]]}
                        for b in boxes
                        if b["name"] == "solder_bridge"
                    ],
                ),
            )
        rows.append({"file": file, "bridge_above_threshold": score, "code": code})
    MET.mkdir(exist_ok=True, parents=True)
    table(MET / "crops.csv", rows)
    counts = [sum(r["code"] == c for r in rows) for c in ("TP", "FP", "FN", "TN")]
    summary = stats(*counts[:3]) | {"tn": counts[3]}
    print(summary)
    (MET / "crops.json").write_text(json.dumps(summary, indent=2))
