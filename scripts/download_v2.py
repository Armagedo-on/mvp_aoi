import functools
import operator
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Lock
from urllib.parse import quote
from urllib.request import urlopen

from aoi import CONFIG

SOURCES = {
    "dataset_v4": "lovelypoet/Uni-Graduate-Thesis-2026/c38a8510afd4d16072d07ca1093788f30239ed71/",
    "416x416": "hugh-98/spotsDatasets/fc202b7acf0731bab99358e26251cd56f4904df1/",
    "image": "lyh111222/PCB-Resistor-dataset/cd3d3b89e677c6c102007bac6f51a64d21c5d67b/",
    "shifted_component": "furkanulger/solder-joint-dataset/2fddbaf6105f442faf760ba78a8f951d2e22ca97/",
}
WEIGHTS = "Duybatne/aoi-inspection-system/6623416e12485517805172994517e1333d5c161c/ml/models/pcb_defect_best.onnx"
DIGEST = "dc451f9958d6219349db315a8bc405fb9e83b9dfa4a25ff109a6440b33a7dd90"
files = functools.reduce(
    operator.iadd,
    [
        Path(__file__).with_name(k + ".txt").read_text().splitlines()
        for k in ["v4", "extra"]
    ],
    [],
)
budget = CONFIG["download_limit_mb"] * 1000000
lock = Lock()


def get(f):
    global budget
    path = Path("datasets") / f if f else Path("models/assembly.onnx")
    if path.exists():
        if not f and sha256(path.read_bytes()).hexdigest() != DIGEST:
            raise ValueError(path)
        return
    src = (
        SOURCES["image" if f.startswith("GT/") else f.split("/")[0]] + quote(f)
        if f
        else WEIGHTS
    )
    for i in range(3):
        try:
            with urlopen(
                "https://raw.githubusercontent.com/" + src, timeout=60
            ) as response:
                chunks = []
                while True:
                    with lock:
                        if budget <= 0:
                            raise ValueError("download_limit_mb")
                        chunk = response.read(min(131072, budget))
                        budget -= len(chunk)
                    if not chunk:
                        break
                    chunks.append(chunk)
            data = b"".join(chunks)
            if not data or not f and sha256(data).hexdigest() != DIGEST:
                raise ValueError(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return
        except OSError:
            if i == 2:
                raise


if __name__ == "__main__":
    get("")
    extra = [
        p.replace("JPEGImages", "Annotations").replace(".jpg", ".xml")
        for p in files
        if p.startswith("416x416")
    ]
    extra.extend(p.replace("image/", "GT/") for p in files if p.startswith("image/"))
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(get, files + extra))
