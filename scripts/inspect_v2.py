"""One image at a time. Never writes to baseline directories."""

import argparse
from pathlib import Path

from aoi import read, save
from engine import ROOT, Engine

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument(
        "--model", choices=["YOLO26m", "Assembly", "Both"], default="YOLO26m"
    )
    p.add_argument("--tomb", action="store_true")
    p.add_argument("--mode", choices=["raw", "light", "CLAHE"], default="raw")
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--tile", type=int, default=0)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    opts = vars(p.parse_args())
    files = opts.pop("images")
    engine = Engine()
    for i, path in enumerate(files):
        im, r = engine.inspect(read(path), **opts)
        r["file"] = str(path)
        save(ROOT / "predictions" / f"{opts['model']}_{i}_{path.stem}.png", im, r)
        print(path, r["status"], len(r["boxes"]), round(r["ms"]))
