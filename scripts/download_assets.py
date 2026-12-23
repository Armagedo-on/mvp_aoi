import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

MODEL_HASH = "78ab4614411aff641756a077a862749488f30509aa5a06cfacd64f64f44246c6"
DATA = "hshgogogo/pcb-solder-defect-yolov8-experiment/667136e70620f07f6da4e07bbcc5414d35004e26/datasets/pcb_solder/"
FILES = Path(__file__).with_name("test_files.txt").read_text().splitlines()


def fetch(url, path, digest=None):
    p = Path(path)
    if p.exists() and (not digest or sha256(p.read_bytes()).hexdigest() == digest):
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        try:
            with urlopen("https://raw.githubusercontent.com/" + url, timeout=90) as r:
                data = r.read()
            if not data or digest and sha256(data).hexdigest() != digest:
                raise ValueError(path)
            p.write_bytes(data)
            return
        except OSError:
            if i == 2:
                raise
            time.sleep(2)


def pair(file):
    for item in ["images/" + file, "labels/" + Path(file).stem + ".txt"]:
        fetch(DATA + item.replace("/", "/test/"), "datasets/" + item)


if __name__ == "__main__":
    fetch(
        "ParsaVictor/pcb-solder-defect-detection-yolo26/0169131415e5d75d6949afa3ab9dc395c72b93ef/weights/best.pt",
        "models/best.pt",
        MODEL_HASH,
    )
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(pair, FILES))
    for f in ["missing-lots.png", "mostly-ok.png", "missing.PNG"]:
        fetch(
            "aryan-programmer/pcb-fault-detection/6e1c728a02d3389718225856384fab9b132c3532/test_images/"
            + f,
            "datasets/" + f,
        )
