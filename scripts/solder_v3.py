import json
from pathlib import Path

from aoi import Detector, read, table
from board import ROOT

if __name__ == "__main__":
    model = Detector()
    rows = []
    for file in sorted(Path("datasets/v3").glob("*.jpg")):
        boxes = model.inspect(read(file))[1]["boxes"]
        rows.append(
            {
                "file": file.name,
                "native": len(
                    json.loads((ROOT / "solder" / (file.stem + ".json")).read_text())
                ),
                "baseline": sum(b["score"] >= 0.25 for b in boxes),
                "candidates": len(boxes),
                "train_size": model.model.ckpt["train_args"]["imgsz"],
            }
        )
    table(ROOT / "smoke.csv", rows)
