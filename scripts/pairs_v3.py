import json

import cv2 as cv

from aoi import read, table
from board import ROOT, inspect_reference, render, voc
from scripts.reference import compare
from scripts.study import peak


def run():
    rows = []
    for key, gold, test in [
        ("nano", "nano/1", "nano/1.1"),
        ("control", "nano/1", "nano/1"),
        ("normal", "visa/normal", "visa/false-alarm"),
        ("anomaly", "visa/normal", "visa/anomaly"),
        ("roland", "golden", "inspect"),
        ("reject", "visa/normal", "nano/1"),
    ]:
        path = ROOT / "pairs" / key
        path.mkdir(exist_ok=True, parents=True)
        ref = read("datasets/" + gold + ".jpg")
        im = read("datasets/" + test + ".jpg")
        old = compare(ref, im)[1]
        expected = voc("datasets/nano/1.xml") if gold == "nano/1" else None
        aligned, diff, r = inspect_reference(ref, im, expected)
        row = {
            "pair": key,
            "reference": gold,
            "image": test,
            "old_regions": len(old["boxes"]),
            "alignment": aligned is not None,
            "status": r["status"],
            "regions": len(r["boxes"]),
            "ms": r["ms"],
            "peak": peak(),
        }
        if aligned is not None:
            cv.imwrite(str(path / "aligned.jpg"), aligned)
            cv.imwrite(
                str(path / "map.jpg"), cv.applyColorMap(diff, cv.COLORMAP_INFERNO)
            )
            cv.imwrite(str(path / "regions.jpg"), render(aligned, r["boxes"]))
            if expected:
                test_gt = {o["id"]: o for o in voc("datasets/" + test + ".xml")}
                for c in r["checks"]:
                    obj = test_gt.get(c["id"])
                    c["truth"] = (
                        "missing"
                        if not obj
                        else "rotated"
                        if obj["rotated"]
                        else "normal"
                    )
                    c["decision"] = (
                        "NA"
                        if c["status"] == "NOT INSPECTED"
                        else (
                            "T"
                            if (c["truth"] != "normal")
                            == (c["status"] == "REVIEW REQUIRED")
                            else "F"
                        )
                        + ("P" if c["status"] == "REVIEW REQUIRED" else "N")
                    )
                row.update(
                    {
                        k: sum(c["decision"] == k for c in r["checks"])
                        for k in ["TP", "FP", "FN", "TN", "NA"]
                    }
                )
        (path / "details.json").write_text(json.dumps(r, indent=2))
        print(row, flush=True)
        rows.append(row)
    table(ROOT / "pairs.csv", rows, list(dict.fromkeys(k for r in rows for k in r)))


if __name__ == "__main__":
    run()
