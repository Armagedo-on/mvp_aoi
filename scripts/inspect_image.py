import argparse
from pathlib import Path

from aoi import CONFIG, OUT, Detector, read, save

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--tile", type=int, default=0)
    for key in ["size", "conf", "iou"]:
        p.add_argument("--" + key, type=type(CONFIG[key]), default=CONFIG[key])
    args = vars(p.parse_args())
    files = args.pop("images")
    m = Detector()
    for file in files:
        image, result = m.inspect(read(file), **args)
        result["file"] = str(file)
        save(OUT / "predictions" / (file.stem + ".png"), image, result)
        print(file, result["status"], len(result["boxes"]), round(result["ms"]), "ms")
